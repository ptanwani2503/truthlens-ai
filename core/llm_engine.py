"""
──────────────────
LLM layer using the Anthropic Claude API for:
  1. Trustworthy article summarization
  2. Claim-by-claim fact assessment
  3. Bias detection
  4. Context enrichment via web search tool

All prompts are designed to produce structured, citation-aware output.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# ── Output models ────────────────────────────────────────────────

@dataclass
class ArticleSummary:
    headline_summary: str        # one sentence
    key_points: list[str]        # 3-5 bullet points
    what_is_claimed: str         # what the article asserts
    who_benefits: str            # potential bias perspective
    missing_context: str         # what's notably absent
    tone_assessment: str         # neutral / opinionated / alarmist / etc.
    recommended_action: str      # "Trust & share" / "Verify before sharing" / "Do not share"
    full_summary: str            # 2-3 paragraph balanced summary


@dataclass
class ClaimVerdict:
    claim: str
    verdict: str          # "LIKELY TRUE" | "UNVERIFIED" | "MISLEADING" | "LIKELY FALSE"
    confidence: str       # "HIGH" | "MEDIUM" | "LOW"
    reasoning: str
    suggested_sources: list[str]


@dataclass
class BiasReport:
    detected_bias_type: str       # "political", "commercial", "none detected", etc.
    bias_direction: str           # "left", "right", "corporate", "none"
    evidence: list[str]
    loaded_language_examples: list[str]
    balance_assessment: str


@dataclass
class LLMAnalysisResult:
    summary: Optional[ArticleSummary] = None
    claim_verdicts: list[ClaimVerdict] = field(default_factory=list)
    bias_report: Optional[BiasReport] = None
    llm_credibility_comment: str = ""
    error: str = ""


# ── Prompt templates ──────────────────────────────────────────────

SUMMARY_PROMPT = """You are a professional fact-checking journalist and media literacy expert.

Your task: Analyze the article below and produce a structured, neutral, trustworthy summary that helps readers decide whether to trust and share this content.

Article text:
<article>
{article_text}
</article>

Article metadata:
- Source: {source}
- Title: {title}
- Credibility pre-score: {credibility_score}/100 ({verdict})
- Red flags detected: {red_flags}
- Positive signals: {positive_signals}

Respond ONLY with a valid JSON object in exactly this structure:
{{
  "headline_summary": "One sentence describing the core claim of this article.",
  "key_points": [
    "Key point 1",
    "Key point 2",
    "Key point 3"
  ],
  "what_is_claimed": "What the article asserts as fact.",
  "who_benefits": "Who gains from this narrative being believed (potential bias indicator).",
  "missing_context": "What important context or counterpoints are absent.",
  "tone_assessment": "neutral | opinionated | alarmist | sensationalist | balanced",
  "recommended_action": "Trust & share | Verify before sharing | Do not share",
  "full_summary": "One short paragraph summary of the article."
}}

Rules:
- Never add text outside the JSON.
- Be precise. If information is unavailable, say so honestly.
- The full_summary must be objective and balanced, even if the article is not.
- Flag speculation clearly.
"""

CLAIM_CHECK_PROMPT = """You are a fact-checker. Assess each claim below from the article.

Article excerpt:
<article>
{article_text}
</article>

Claims to assess:
{claims_json}

Respond ONLY with a JSON array:
[
  {{
    "claim": "exact claim text",
    "verdict": "LIKELY TRUE | UNVERIFIED | MISLEADING | LIKELY FALSE",
    "confidence": "HIGH | MEDIUM | LOW",
    "reasoning": "Brief explanation referencing established knowledge.",
    "suggested_sources": ["Source 1 to verify", "Source 2 to verify"]
  }}
]

Rules:
- Use "UNVERIFIED" when you lack sufficient information to judge.
- Never fabricate sources.
- Keep reasoning under 80 words per claim.
- Only return the JSON array, nothing else.
"""

BIAS_PROMPT = """Analyze this article for bias. Reply ONLY with valid JSON. No extra text.

Article: {article_text}

Rules:
- Keep evidence points SHORT (max 10 words each)
- No quotes or apostrophes inside values
- Max 2 evidence points
- Max 2 loaded language examples

JSON format:
{{
  "detected_bias_type": "sensationalist",
  "bias_direction": "none",
  "evidence": [
    "Uses exaggerated health claims without proof",
    "Appeals to conspiracy theories"
  ],
  "loaded_language_examples": [
    "miracle cure",
    "they dont want you to know"
  ],
  "balance_assessment": "Article is completely one-sided with no expert sources."
}}
"""


# ── LLM engine ───────────────────────────────────────────────────

class LLMEngine:
    """
    Wraps the Anthropic Messages API to perform summarization,
    claim checking, and bias analysis.
    """

    MODEL = "llama3.2"      # or "mistral", "gemma3", whatever ollama list showed
    MAX_TOKENS = 4096
    MAX_ARTICLE_CHARS = 800  # stay within context budget

    def __init__(self, api_key: Optional[str] = None):
     self._api_key = ""        
     self._client = None
     self._init_client()

    def _init_client(self):
     try:
        import requests
        # Test if Ollama is running
        resp = requests.get("http://localhost:11434/api/tags", timeout=3)
        if resp.status_code == 200:
            self._client = "ollama"
            logger.info("Ollama client initialised.")
        else:
            logger.warning("Ollama not responding.")
     except Exception as exc:
        logger.warning("Ollama not available: %s", exc) 

    # ── Public API ───────────────────────────────────────────────

    def analyze(
        self,
        analysis_result,
        credibility_report,
        check_claims: bool = True,
        detect_bias: bool = True,
    ) -> LLMAnalysisResult:
        """Full LLM analysis of an article."""
        if not self._client:
            return LLMAnalysisResult(error="LLM client not available. Check API key.")

        text = analysis_result.raw_text[:self.MAX_ARTICLE_CHARS]
        title = analysis_result.metadata.title
        source = analysis_result.metadata.source_domain
        score = credibility_report.overall_score
        verdict = credibility_report.verdict
        flags = "\n".join(credibility_report.red_flags) or "None"
        positives = "\n".join(credibility_report.positive_signals) or "None"

        # 1. Summary
        summary = self._get_summary(text, title, source, score, verdict, flags, positives)

        # 2. Claim verdicts
        claim_verdicts: list[ClaimVerdict] = []
        if check_claims and analysis_result.extracted_claims:
            claim_verdicts = self._check_claims(
                text, analysis_result.extracted_claims[:3]
            )

        # 3. Bias
        bias_report = None
        if detect_bias:
            bias_report = self._detect_bias(text)

        return LLMAnalysisResult(
            summary=summary,
            claim_verdicts=claim_verdicts,
            bias_report=bias_report,
            llm_credibility_comment=self._credibility_comment(score, verdict),
        )

    # ── Private helpers ──────────────────────────────────────────

    def _call(self, prompt: str) -> str:
     import requests
     response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": self.MODEL,
            "prompt": prompt,
            "stream": False,
           "options": {
            "num_predict": 2048,
            "temperature": 0.1,
            "num_ctx": 4096,
            "stop": ["}}}"]   
             }
        },
        timeout=180,                      
    )
     response.raise_for_status()
     return response.json()["response"].strip()

    def _parse_json(self, raw: str, fallback):
        """Safely parse JSON, stripping markdown fences if present."""
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        try:
            return json.loads(raw.strip())
        except json.JSONDecodeError as exc:
            logger.error("JSON parse failed: %s\nRaw: %s", exc, raw[:300])
            return fallback

    def _get_summary(
        self, text, title, source, score, verdict, flags, positives
    ) -> Optional[ArticleSummary]:
        prompt = SUMMARY_PROMPT.format(
            article_text=text,
            title=title,
            source=source,
            credibility_score=score,
            verdict=verdict,
            red_flags=flags,
            positive_signals=positives,
        )
        try:
            raw = self._call(prompt)
            data = self._parse_json(raw, {})
            if not data:
                return None
            return ArticleSummary(
                headline_summary=data.get("headline_summary", ""),
                key_points=data.get("key_points", []),
                what_is_claimed=data.get("what_is_claimed", ""),
                who_benefits=data.get("who_benefits", ""),
                missing_context=data.get("missing_context", ""),
                tone_assessment=data.get("tone_assessment", ""),
                recommended_action=data.get("recommended_action", "Verify before sharing"),
                full_summary=data.get("full_summary", ""),
            )
        except Exception as exc:
            logger.error("Summary generation failed: %s", exc)
            return None

    def _check_claims(self, text: str, claims: list) -> list[ClaimVerdict]:
        claims_json = json.dumps(
            [{"claim": c.text, "type": c.claim_type} for c in claims],
            indent=2
        )
        prompt = CLAIM_CHECK_PROMPT.format(
            article_text=text[:6000],
            claims_json=claims_json,
        )
        try:
            raw = self._call(prompt)
            data = self._parse_json(raw, [])
            results = []
            for item in (data if isinstance(data, list) else []):
                results.append(ClaimVerdict(
                    claim=item.get("claim", ""),
                    verdict=item.get("verdict", "UNVERIFIED"),
                    confidence=item.get("confidence", "LOW"),
                    reasoning=item.get("reasoning", ""),
                    suggested_sources=item.get("suggested_sources", []),
                ))
            return results
        except Exception as exc:
            logger.error("Claim checking failed: %s", exc)
            return []

    def _detect_bias(self, text: str) -> Optional[BiasReport]:
        prompt = BIAS_PROMPT.format(article_text=text[:8000])
        try:
            raw = self._call(prompt)
            data = self._parse_json(raw, {})
            if not data:
                return None
            return BiasReport(
                detected_bias_type=data.get("detected_bias_type", "unknown"),
                bias_direction=data.get("bias_direction", "none"),
                evidence=data.get("evidence", []),
                loaded_language_examples=data.get("loaded_language_examples", []),
                balance_assessment=data.get("balance_assessment", ""),
            )
        except Exception as exc:
            logger.error("Bias detection failed: %s", exc)
            return None

    def _credibility_comment(self, score: float, verdict: str) -> str:
        if score >= 75:
            return (
                "This article comes from indicators consistent with reliable journalism. "
                "Always cross-reference with primary sources for important decisions."
            )
        if score >= 55:
            return (
                "This article shows mixed signals. Some claims may be well-sourced "
                "while others lack attribution. Verify key facts independently."
            )
        if score >= 35:
            return (
                "Multiple credibility red flags detected. Exercise significant caution. "
                "Do not share without independent verification from trusted sources."
            )
        return (
            "Serious credibility concerns identified. This content may be misleading, "
            "satirical, or deliberately false. Do not share."
        )