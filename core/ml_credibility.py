"""
──────────────────────
ML-based credibility scoring layer.

Architecture:
  1. Transformer-based text embeddings (sentence-transformers)
  2. Feature-engineered credibility vector
  3. Ensemble score → CredibilityReport

The TransformerCredibilityScorer uses a zero-shot classifier
(facebook/bart-large-mnli) to classify text along credibility axes
WITHOUT needing labelled training data.

For a production system, swap in a fine-tuned BERT/RoBERTa
trained on LIAR, FakeNewsNet, or WELFake dataset.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class CredibilityReport:
    """Final credibility assessment output."""
    overall_score: float          # 0–100 (higher = more credible)
    confidence: float             # 0–1 (model confidence in score)
    verdict: str                  # "HIGH" | "MEDIUM" | "LOW" | "VERY LOW"
    verdict_color: str            # "green" | "yellow" | "orange" | "red"
    score_breakdown: dict[str, float] = field(default_factory=dict)
    red_flags: list[str] = field(default_factory=list)
    positive_signals: list[str] = field(default_factory=list)
    ml_label: str = ""            # raw zero-shot label
    ml_label_score: float = 0.0   # raw zero-shot confidence


# ── Feature vector builder ────────────────────────────────────────

def build_feature_vector(analysis_result) -> dict[str, float]:
    """
    Convert an ArticleAnalysisResult into a flat numeric feature dict.
    Each feature is normalised to [0, 1].
    """
    nlp = analysis_result.nlp_features
    cred = analysis_result.credibility_signals
    meta = analysis_result.metadata

    features: dict[str, float] = {
        # Source credibility (0=bad, 1=good)
        "known_reliable":    1.0 if cred.known_reliable_source else 0.0,
        "known_unreliable":  1.0 if cred.known_unreliable_source else 0.0,  # penalty
        "has_byline":        1.0 if meta.has_byline else 0.0,
        "has_date":          1.0 if meta.has_date else 0.0,
        "has_citations":     1.0 if meta.has_sources_cited else 0.0,

        # Text quality signals
        "citation_count":    min(cred.citation_count / 20.0, 1.0),
        "quote_attribution": cred.quote_attribution_ratio,
        "readability":       _normalise_readability(nlp.readability_grade),

        # Misinformation signals (lower = better)
        "clickbait":         nlp.clickbait_score,          # penalty
        "emotional_lang":    nlp.emotional_language_ratio * 10,  # penalty
        "sensational_head":  1.0 if cred.sensational_headline else 0.0,  # penalty
        "all_caps":          1.0 if cred.uses_all_caps_excessively else 0.0,  # penalty
        "excess_punct":      1.0 if cred.excessive_punctuation else 0.0,  # penalty
        "subjectivity":      nlp.subjectivity_score,       # penalty (high subjectivity)

        # Content richness
        "word_count":        min(meta.word_count / 1000.0, 1.0),
        "entity_richness":   min(sum(len(v) for v in nlp.named_entities.values()) / 20.0, 1.0),
        "claim_count":       min(len(analysis_result.extracted_claims) / 10.0, 1.0),
    }
    return features


def _normalise_readability(grade: float) -> float:
    """
    Grade 6–12 is ideal for general news. Map to 0-1 (1 = best).
    Very low or very high grade both reduce score.
    """
    if grade == 0:
        return 0.5
    if 6 <= grade <= 12:
        return 1.0
    if grade < 6:
        return grade / 6.0
    return max(0.0, 1.0 - (grade - 12) / 8.0)


# ── Rule-based scorer (no model needed) ──────────────────────────

class RuleBasedCredibilityScorer:
    """
    Fast, deterministic scorer using the feature vector.
    Useful as a fallback or for real-time scoring.
    """

    WEIGHTS = {# Positive contributors
        "known_reliable":    +30.0,
        "has_byline":        +10.0,
        "has_date":          +8.0,
        "has_citations":     +10.0,
        "citation_count":    +12.0,
        "quote_attribution": +2.0,
        "readability":       +6.0,
        "word_count":        +4.0,
        "entity_richness":   +4.0,
        # Negative contributors (subtracted)
        "known_unreliable":  -40.0,
        "clickbait":         -20.0,
        "emotional_lang":    -15.0,
        "sensational_head":  -20.0,
        "all_caps":          -15.0,
        "excess_punct":      -12.0,
        "subjectivity":      -12.0,
    }

    BASE_SCORE = 30.0

    def score(self, analysis_result) -> CredibilityReport:
        features = build_feature_vector(analysis_result)
        raw = self.BASE_SCORE
        breakdown: dict[str, float] = {}

        for feat, weight in self.WEIGHTS.items():
            val = features.get(feat, 0.0)
            contribution = weight * val
            breakdown[feat] = round(contribution, 2)
            raw += contribution

        score = max(0.0, min(100.0, raw))
        red_flags, positives = self._collect_flags(features, analysis_result)

        return CredibilityReport(
            overall_score=round(score, 1),
            confidence=0.70,  # rule-based is less confident than ML
            verdict=_score_to_verdict(score),
            verdict_color=_score_to_color(score),
            score_breakdown=breakdown,
            red_flags=red_flags,
            positive_signals=positives,
            ml_label="rule-based",
            ml_label_score=score / 100.0,
        )

    def _collect_flags(self, features: dict, analysis_result) -> tuple[list, list]:
        cred = analysis_result.credibility_signals
        meta = analysis_result.metadata
        nlp  = analysis_result.nlp_features
        flags, positives = [], []

        if features["known_unreliable"]:
            flags.append("⚠️ Source is on known unreliable/satire list")
        if features["clickbait"] > 0.5:
            flags.append(f"⚠️ High clickbait headline score ({nlp.clickbait_score:.0%})")
        if features["sensational_head"]:
            flags.append("⚠️ Headline contains sensationalist language")
        if features["all_caps"]:
            flags.append("⚠️ Excessive ALL-CAPS usage detected")
        if features["excess_punct"]:
            flags.append("⚠️ Excessive exclamation/question marks")
        if features["subjectivity"] > 0.6:
            flags.append(f"⚠️ High subjective language ({nlp.subjectivity_score:.0%})")
        if not meta.has_byline:
            flags.append("⚠️ No author byline found")
        if not meta.has_date:
            flags.append("⚠️ No publication date found")
        if cred.citation_count < 2:
            flags.append("⚠️ Very few citations or sources referenced")

        if features["known_reliable"]:
            positives.append("✅ Source is a recognised reliable outlet")
        if meta.has_byline:
            positives.append("✅ Article has a named author")
        if meta.has_date:
            positives.append("✅ Publication date present")
        if cred.citation_count >= 5:
            positives.append(f"✅ Well-cited article ({cred.citation_count} references)")
        if cred.quote_attribution_ratio >= 0.8 and cred.quote_attribution_ratio <= 1.0:
            positives.append("✅ Quotes are consistently attributed to sources")
        if features["readability"] >= 0.8:
            positives.append("✅ Professional reading level")

        return flags, positives


# ── Transformer-based zero-shot scorer ───────────────────────────

class TransformerCredibilityScorer:
    """
    Uses facebook/bart-large-mnli for zero-shot classification.
    Labels: ["reliable factual reporting", "misinformation or propaganda",
             "opinion or commentary", "satire"]

    Requires: pip install transformers torch
    Falls back to RuleBasedCredibilityScorer if unavailable.
    """

    CANDIDATE_LABELS = [
        "reliable factual reporting",
        "misinformation or propaganda",
        "opinion or commentary",
        "satire or parody",
    ]

    def __init__(self):
        self._pipeline = None
        self._rule_scorer = RuleBasedCredibilityScorer()
        self._load_pipeline()

    def _load_pipeline(self):
        try:
            from transformers import pipeline
            logger.info("Loading zero-shot classification pipeline…")
            self._pipeline = pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli",
                device=-1,  # CPU; set to 0 for GPU
            )
            logger.info("Transformer pipeline ready.")
        except Exception as exc:
            logger.warning("Transformer unavailable (%s); using rule-based fallback.", exc)
            self._pipeline = None

    def score(self, analysis_result) -> CredibilityReport:
        # Always compute rule-based first
        base_report = self._rule_scorer.score(analysis_result)

        if self._pipeline is None:
            return base_report

        # Run zero-shot on a 512-token excerpt (first ~2000 chars)
        excerpt = analysis_result.raw_text[:2000].strip()
        if not excerpt:
            return base_report

        try:
            result = self._pipeline(excerpt, self.CANDIDATE_LABELS, multi_label=False)
            top_label: str = result["labels"][0]
            top_score: float = result["scores"][0]

            # Adjust rule-based score based on zero-shot label
            adjustment = _label_adjustment(top_label, top_score)
            adjusted_score = max(0.0, min(100.0, base_report.overall_score + adjustment))
            confidence = min(0.7 + top_score * 0.25, 0.95)

            return CredibilityReport(
                overall_score=round(adjusted_score, 1),
                confidence=round(confidence, 2),
                verdict=_score_to_verdict(adjusted_score),
                verdict_color=_score_to_color(adjusted_score),
                score_breakdown=base_report.score_breakdown,
                red_flags=base_report.red_flags,
                positive_signals=base_report.positive_signals,
                ml_label=top_label,
                ml_label_score=round(top_score, 3),
            )
        except Exception as exc:
            logger.error("Transformer scoring failed: %s", exc)
            return base_report


def _label_adjustment(label: str, confidence: float) -> float:
    """Map zero-shot label to numeric score adjustment."""
    adjustments = {
        "reliable factual reporting":    +15.0 * confidence,
        "opinion or commentary":         -5.0  * confidence,
        "satire or parody":              -30.0 * confidence,
        "misinformation or propaganda":  -35.0 * confidence,
    }
    return adjustments.get(label, 0.0)


# ── Sentence-level claim credibility ─────────────────────────────

class ClaimCredibilityScorer:
    """
    Score individual extracted claims for likely truthfulness
    using semantic similarity to known fact patterns.
    Requires: sentence-transformers
    """

    def __init__(self):
        self._model = None
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("Sentence transformer loaded for claim scoring.")
        except Exception as exc:
            logger.warning("Sentence-transformers unavailable: %s", exc)

    def score_claims(self, claims: list, context_text: str) -> list[dict]:
        """
        Returns list of {claim_text, plausibility_score, reasoning}.
        Without the model, returns neutral plausibility.
        """
        scored = []
        for claim in claims:
            scored.append({
                "claim": claim.text,
                "type": claim.claim_type,
                "heuristic_confidence": claim.confidence,
                "plausibility_score": claim.confidence,  # ML will refine
                "needs_verification": claim.confidence < 0.7,
            })
        return scored


# ── Helpers ──────────────────────────────────────────────────────

def _score_to_verdict(score: float) -> str:
    if score >= 75:
        return "HIGH"
    if score >= 55:
        return "MEDIUM"
    if score >= 35:
        return "LOW"
    return "VERY LOW"


def _score_to_color(score: float) -> str:
    if score >= 75:
        return "green"
    if score >= 55:
        return "yellow"
    if score >= 35:
        return "orange"
    return "red"