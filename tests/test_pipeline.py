"""
tests/test_pipeline.py
──────────────────────
Unit and integration tests.
Run with: pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from core.article_analyzer import (
    ArticleAnalyzer,
    _clickbait_score,
    _flesch_kincaid_grade,
    _count_citation_patterns,
    _emotional_language_ratio,
    KNOWN_RELIABLE_DOMAINS,
)
from core.ml_credibility import (
    RuleBasedCredibilityScorer,
    _score_to_verdict,
    _score_to_color,
)
from core.pipeline import FactCheckPipeline


# ── Sample articles ───────────────────────────────────────────────

RELIABLE_TEXT = """
Reuters — Scientists at the National Institutes of Health (NIH) published 
new research today showing that regular exercise reduces the risk of 
cardiovascular disease by 30%, according to a peer-reviewed study in the 
New England Journal of Medicine. Dr. Sarah Chen, lead author, stated: 
"Our study followed 10,000 participants over five years." The research 
was funded by a federal grant and independently reviewed by three 
biostatisticians. Critics note the sample was predominantly urban.
"""

UNRELIABLE_TEXT = """
SHOCKING!!! The DEEP STATE is HIDING the TRUTH about vaccines!! 
Doctors HATE this one weird trick to cure everything in 7 days. 
Mainstream media doesn't want you to know what THEY discovered.
Share this NOW before it gets DELETED!!! You won't believe what happens next...
"""

OPINION_TEXT = """
I believe the government's approach to climate policy is fundamentally flawed. 
In my opinion, the regulations proposed last month seem excessive and probably 
won't achieve the stated goals. Officials appear to have ignored economic concerns. 
Perhaps a market-based approach would be more effective, but allegedly the 
administration has already ruled this out.
"""


# ── NLP utility tests ─────────────────────────────────────────────

class TestNLPUtilities:
    def test_clickbait_score_high(self):
        title = "You Won't Believe These 10 Shocking Secrets Doctors HATE"
        assert _clickbait_score(title) > 0.5

    def test_clickbait_score_low(self):
        title = "Federal Reserve raises interest rates by 0.25 percentage points"
        assert _clickbait_score(title) < 0.2

    def test_readability_grade_reasonable(self):
        grade = _flesch_kincaid_grade(RELIABLE_TEXT)
        assert 0 < grade < 20

    def test_citation_count(self):
        count = _count_citation_patterns(RELIABLE_TEXT)
        assert count >= 3

    def test_citation_count_low_for_unreliable(self):
        count = _count_citation_patterns(UNRELIABLE_TEXT)
        assert count < 2

    def test_emotional_ratio_unreliable(self):
        ratio = _emotional_language_ratio(UNRELIABLE_TEXT)
        assert ratio > 0.01

    def test_known_domains(self):
        assert "reuters.com" in KNOWN_RELIABLE_DOMAINS
        assert "bbc.com" in KNOWN_RELIABLE_DOMAINS


# ── Analyzer tests ────────────────────────────────────────────────

class TestArticleAnalyzer:
    def setup_method(self):
        self.analyzer = ArticleAnalyzer(use_spacy=False)  # no spaCy for CI

    def test_analyze_text_returns_result(self):
        result = self.analyzer.analyze_text(RELIABLE_TEXT, url="https://reuters.com/test")
        assert result is not None
        assert result.raw_text == RELIABLE_TEXT

    def test_nlp_features_populated(self):
        result = self.analyzer.analyze_text(RELIABLE_TEXT)
        assert len(result.nlp_features.sentences) > 0
        assert len(result.nlp_features.top_keywords) > 0
        assert result.nlp_features.readability_grade > 0

    def test_claims_extracted(self):
        result = self.analyzer.analyze_text(RELIABLE_TEXT)
        # Should find at least one statistic (30%)
        assert len(result.extracted_claims) >= 1

    def test_credibility_signals_reliable_source(self):
        result = self.analyzer.analyze_text(RELIABLE_TEXT, url="https://reuters.com/article")
        assert result.credibility_signals.citation_count > 0

    def test_empty_text_handled_gracefully(self):
        result = self.analyzer.analyze_text("")
        assert result is not None
        assert result.metadata.word_count == 0


# ── ML credibility scorer tests ────────────────────────────────────

class TestMLCredibility:
    def setup_method(self):
        self.analyzer = ArticleAnalyzer(use_spacy=False)
        self.scorer = RuleBasedCredibilityScorer()

    def score_text(self, text, url=""):
        analysis = self.analyzer.analyze_text(text, url=url)
        return self.scorer.score(analysis)

    def test_reliable_text_scores_higher(self):
        reliable = self.score_text(RELIABLE_TEXT, "https://reuters.com/a")
        unreliable = self.score_text(UNRELIABLE_TEXT, "https://infowars.com/b")
        assert reliable.overall_score > unreliable.overall_score

    def test_verdict_thresholds(self):
        assert _score_to_verdict(80) == "HIGH"
        assert _score_to_verdict(60) == "MEDIUM"
        assert _score_to_verdict(40) == "LOW"
        assert _score_to_verdict(20) == "VERY LOW"

    def test_color_thresholds(self):
        assert _score_to_color(80) == "green"
        assert _score_to_color(60) == "yellow"
        assert _score_to_color(40) == "orange"
        assert _score_to_color(20) == "red"

    def test_red_flags_detected_for_unreliable(self):
        report = self.score_text(UNRELIABLE_TEXT)
        assert len(report.red_flags) > 0

    def test_score_bounds(self):
        for text in [RELIABLE_TEXT, UNRELIABLE_TEXT, OPINION_TEXT, ""]:
            report = self.score_text(text)
            assert 0 <= report.overall_score <= 100

    def test_score_report_has_breakdown(self):
        report = self.score_text(RELIABLE_TEXT)
        assert "known_reliable" in report.score_breakdown


# ── Pipeline integration tests (no LLM) ──────────────────────────

class TestPipelineNoLLM:
    """Tests that run without an API key (LLM disabled)."""

    def setup_method(self):
        self.pipeline = FactCheckPipeline(
            anthropic_api_key="",  # no key → LLM disabled
            use_spacy=False,
            use_transformer=False,
        )

    def test_run_text_reliable(self):
        report = self.pipeline.run_text(RELIABLE_TEXT)
        assert report.credibility_score > 0
        assert report.credibility_verdict in {"HIGH", "MEDIUM", "LOW", "VERY LOW"}
        assert isinstance(report.red_flags, list)
        assert isinstance(report.positive_signals, list)

    def test_run_text_unreliable(self):
        report = self.pipeline.run_text(UNRELIABLE_TEXT)
        assert report.credibility_score < 60

    def test_report_has_keywords(self):
        report = self.pipeline.run_text(RELIABLE_TEXT)
        assert len(report.top_keywords) > 0

    def test_report_serialisable(self):
        import json
        report = self.pipeline.run_text(RELIABLE_TEXT)
        data = report.to_dict()
        serialized = json.dumps(data)
        assert len(serialized) > 100

    def test_markdown_output(self):
        report = self.pipeline.run_text(RELIABLE_TEXT)
        md = report.to_markdown()
        assert "FactCheck Report" in md
        assert "Credibility Score" in md

    def test_processing_time_recorded(self):
        report = self.pipeline.run_text(RELIABLE_TEXT)
        assert report.processing_time_seconds > 0

    def test_claim_count_recorded(self):
        report = self.pipeline.run_text(RELIABLE_TEXT)
        assert report.extracted_claim_count >= 0


# ── Parametrized edge cases ────────────────────────────────────────

@pytest.mark.parametrize("text,min_score", [
    ("", 0),
    ("Hello.", 0),
    (RELIABLE_TEXT, 30),
])
def test_score_floor_parametrized(text, min_score):
    analyzer = ArticleAnalyzer(use_spacy=False)
    scorer = RuleBasedCredibilityScorer()
    result = analyzer.analyze_text(text)
    report = scorer.score(result)
    assert report.overall_score >= min_score