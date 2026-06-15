"""
core/pipeline.py
────────────────
FactCheckPipeline — master orchestrator.

Usage:
    pipeline = FactCheckPipeline.from_env()
    report   = pipeline.run_url("https://example.com/article")
    report   = pipeline.run_text("Article body text here…")

    print(report.to_markdown())
    report.save_json("output/report.json")
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

from .article_analyzer import ArticleAnalyzer
from .ml_credibility import (
    RuleBasedCredibilityScorer,
    TransformerCredibilityScorer,
    CredibilityReport,
)
from .llm_engine import LLMEngine, LLMAnalysisResult

logger = logging.getLogger(__name__)


@dataclass
class FactCheckReport:
    """Complete fact-check report for one article."""
    # ── Inputs ──────────────────────────────────────────────
    url: str
    title: str
    source_domain: str
    word_count: int
    analysis_timestamp: str

    # ── Scores ──────────────────────────────────────────────
    credibility_score: float
    credibility_verdict: str
    credibility_color: str
    credibility_confidence: float

    # ── NLP Highlights ──────────────────────────────────────
    top_keywords: list[str]
    named_entities: dict[str, list[str]]
    extracted_claim_count: int
    readability_grade: float
    sentiment: float
    subjectivity: float
    clickbait_score: float

    # ── Credibility Detail ──────────────────────────────────
    red_flags: list[str]
    positive_signals: list[str]
    score_breakdown: dict[str, float]

    # ── LLM Output ──────────────────────────────────────────
    headline_summary: str
    key_points: list[str]
    full_summary: str
    what_is_claimed: str
    missing_context: str
    tone: str
    recommended_action: str
    bias_type: str
    bias_direction: str
    loaded_language: list[str]
    bias_evidence: list[str]
    claim_verdicts: list[dict]

    # ── Meta ─────────────────────────────────────────────────
    processing_time_seconds: float
    errors: list[str] = field(default_factory=list)

    # ── Formatters ───────────────────────────────────────────

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info("Report saved to %s", path)

    def to_markdown(self) -> str:
        verdict_emoji = {
            "HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🟠", "VERY LOW": "🔴"
        }.get(self.credibility_verdict, "⚪")

        action_emoji = {
            "Trust & share": "✅",
            "Verify before sharing": "⚠️",
            "Do not share": "🚫",
        }.get(self.recommended_action, "❓")

        lines = [
            f"# FactCheck Report",
            f"",
            f"**Title:** {self.title}",
            f"**Source:** {self.source_domain}  |  **Words:** {self.word_count}",
            f"**Analysed:** {self.analysis_timestamp}",
            f"",
            f"---",
            f"## {verdict_emoji} Credibility Score: {self.credibility_score}/100 — {self.credibility_verdict}",
            f"> Confidence: {self.credibility_confidence:.0%}",
            f"",
            f"### {action_emoji} Recommended Action: {self.recommended_action}",
            f"",
        ]

        if self.headline_summary:
            lines += [f"## Summary", f"", f"**In one sentence:** {self.headline_summary}", f""]

        if self.key_points:
            lines += ["**Key Points:**", ""]
            for kp in self.key_points:
                lines.append(f"- {kp}")
            lines.append("")

        if self.full_summary:
            lines += [f"**Full Summary:**", f"", self.full_summary, f""]

        if self.what_is_claimed:
            lines += [f"**What is Claimed:** {self.what_is_claimed}", f""]

        if self.missing_context:
            lines += [f"**Missing Context:** {self.missing_context}", f""]

        lines += [f"**Tone:** {self.tone}", f""]

        if self.red_flags or self.positive_signals:
            lines += ["---", "## Credibility Signals", ""]
            if self.positive_signals:
                lines.append("**Positive signals:**")
                for p in self.positive_signals:
                    lines.append(f"  {p}")
                lines.append("")
            if self.red_flags:
                lines.append("**Red flags:**")
                for f_ in self.red_flags:
                    lines.append(f"  {f_}")
                lines.append("")

        if self.bias_type and self.bias_type != "none detected":
            lines += [
                "---",
                "## Bias Analysis",
                f"",
                f"**Bias type:** {self.bias_type}  |  **Direction:** {self.bias_direction}",
                f"",
            ]
            if self.loaded_language:
                lines.append(f"**Loaded language examples:** {', '.join(self.loaded_language)}")
            if self.bias_evidence:
                lines.append("\n**Evidence:**")
                for e in self.bias_evidence:
                    lines.append(f"  - {e}")
            lines.append("")

        if self.claim_verdicts:
            lines += ["---", "## Claim Verdicts", ""]
            for cv in self.claim_verdicts:
                emoji = {
                    "LIKELY TRUE": "✅",
                    "UNVERIFIED": "❓",
                    "MISLEADING": "⚠️",
                    "LIKELY FALSE": "❌",
                }.get(cv.get("verdict", ""), "❓")
                lines.append(f"**{emoji} {cv.get('verdict')}** ({cv.get('confidence')} confidence)")
                lines.append(f"> {cv.get('claim', '')[:200]}")
                lines.append(f"> _{cv.get('reasoning', '')}_")
                lines.append("")

        if self.errors:
            lines += ["---", "## Errors", ""]
            for e in self.errors:
                lines.append(f"- {e}")

        lines += [
            "---",
            f"*Processed in {self.processing_time_seconds:.1f}s*",
        ]
        return "\n".join(lines)


# ── Pipeline ─────────────────────────────────────────────────────

class FactCheckPipeline:
    """
    Orchestrates: ArticleAnalyzer → ML Scorer → LLM Engine → FactCheckReport
    """

    def __init__(
        self,
        anthropic_api_key: str = "",
        use_transformer: bool = False,    # set True to use zero-shot model
        use_spacy: bool = True,
        check_claims: bool = True,
        detect_bias: bool = True,
    ):
        self.article_analyzer = ArticleAnalyzer(use_spacy=use_spacy)

        if use_transformer:
            self.ml_scorer = TransformerCredibilityScorer()
        else:
            self.ml_scorer = RuleBasedCredibilityScorer()

        self.llm_engine = LLMEngine(api_key=anthropic_api_key)
        self.check_claims = check_claims
        self.detect_bias = detect_bias

    @classmethod
    def from_env(cls, **kwargs) -> "FactCheckPipeline":
        """Convenience constructor using environment variables."""
        return cls(
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
            **kwargs,
        )

    # ── Public methods ───────────────────────────────────────────

    def run_url(self, url: str) -> FactCheckReport:
        logger.info("Running pipeline on URL: %s", url)
        t0 = time.time()
        analysis = self.article_analyzer.analyze_url(url)
        return self._build_report(analysis, time.time() - t0)

    def run_text(self, text: str, url: str = "") -> FactCheckReport:
        logger.info("Running pipeline on text (%d chars)", len(text))
        t0 = time.time()
        analysis = self.article_analyzer.analyze_text(text, url=url)
        return self._build_report(analysis, time.time() - t0)

    # ── Internal ─────────────────────────────────────────────────

    def _build_report(self, analysis, elapsed_so_far: float) -> FactCheckReport:
        t0 = time.time() - elapsed_so_far  # reconstruct original start time
        errors = list(analysis.analysis_errors)

        # ML score
        cred: CredibilityReport = self.ml_scorer.score(analysis)

        # LLM analysis
        llm_result: LLMAnalysisResult = self.llm_engine.analyze(
            analysis, cred,
            check_claims=self.check_claims,
            detect_bias=self.detect_bias,
        )
        if llm_result.error:
            errors.append(llm_result.error)

        # Assemble report
        meta = analysis.metadata
        nlp  = analysis.nlp_features
        summ = llm_result.summary
        bias = llm_result.bias_report

        from datetime import datetime, timezone
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        return FactCheckReport(
            url=meta.url,
            title=meta.title,
            source_domain=meta.source_domain,
            word_count=meta.word_count,
            analysis_timestamp=timestamp,
            credibility_score=cred.overall_score,
            credibility_verdict=cred.verdict,
            credibility_color=cred.verdict_color,
            credibility_confidence=cred.confidence,
            top_keywords=nlp.top_keywords,
            named_entities=nlp.named_entities,
            extracted_claim_count=len(analysis.extracted_claims),
            readability_grade=nlp.readability_grade,
            sentiment=nlp.sentiment_score,
            subjectivity=nlp.subjectivity_score,
            clickbait_score=nlp.clickbait_score,
            red_flags=cred.red_flags,
            positive_signals=cred.positive_signals,
            score_breakdown=cred.score_breakdown,
            headline_summary=summ.headline_summary if summ else "",
            key_points=summ.key_points if summ else [],
            full_summary=summ.full_summary if summ else "",
            what_is_claimed=summ.what_is_claimed if summ else "",
            missing_context=summ.missing_context if summ else "",
            tone=summ.tone_assessment if summ else "",
            recommended_action=(
            summ.recommended_action if summ
            else "Trust & share" if cred.overall_score >= 75
            else "Verify before sharing" if cred.overall_score >= 45
            else "Do not share"
            ),
            bias_type=bias.detected_bias_type if bias else "not analyzed",
            bias_direction=bias.bias_direction if bias else "none",
            loaded_language=bias.loaded_language_examples if bias else [],
            bias_evidence=bias.evidence if bias else [],
            claim_verdicts=[
                {
                    "claim": cv.claim,
                    "verdict": cv.verdict,
                    "confidence": cv.confidence,
                    "reasoning": cv.reasoning,
                    "suggested_sources": cv.suggested_sources,
                }
                for cv in llm_result.claim_verdicts
            ],
            processing_time_seconds=round(time.time() - t0, 2),
            errors=errors,
        )