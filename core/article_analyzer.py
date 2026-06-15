"""
────────────────────────
Multi-layer article analysis pipeline:
  1. Text extraction & cleaning
  2. NLP feature extraction (spaCy)
  3. Readability & sentiment scoring
  4. Credibility signal detection
  5. Claim extraction for fact-checking
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


# ── Data models ──────────────────────────────────────────────────

@dataclass
class ArticleMetadata:
    url: str = ""
    title: str = ""
    authors: list[str] = field(default_factory=list)
    publish_date: Optional[str] = None
    source_domain: str = ""
    language: str = "en"
    word_count: int = 0
    has_byline: bool = False
    has_date: bool = False
    has_sources_cited: bool = False
    image_count: int = 0
    outbound_links: int = 0


@dataclass
class NLPFeatures:
    sentences: list[str] = field(default_factory=list)
    named_entities: dict[str, list[str]] = field(default_factory=dict)  # {label: [text]}
    noun_chunks: list[str] = field(default_factory=list)
    top_keywords: list[str] = field(default_factory=list)
    sentiment_score: float = 0.0          # -1 (neg) to +1 (pos)
    subjectivity_score: float = 0.0       # 0 (obj) to 1 (subj)
    readability_grade: float = 0.0        # Flesch-Kincaid grade level
    clickbait_score: float = 0.0          # 0-1
    emotional_language_ratio: float = 0.0


@dataclass
class CredibilitySignals:
    domain_age_days: Optional[int] = None
    known_reliable_source: bool = False
    known_unreliable_source: bool = False
    uses_all_caps_excessively: bool = False
    excessive_punctuation: bool = False
    sensational_headline: bool = False
    quote_attribution_ratio: float = 0.0   # how often quotes are attributed
    citation_count: int = 0
    spelling_errors_detected: int = 0
    author_verifiable: bool = False


@dataclass
class ExtractedClaim:
    text: str
    sentence_index: int
    claim_type: str   # "statistic", "attribution", "assertion", "prediction"
    entities_involved: list[str] = field(default_factory=list)
    confidence: float = 0.0


@dataclass
class ArticleAnalysisResult:
    raw_text: str
    metadata: ArticleMetadata
    nlp_features: NLPFeatures
    credibility_signals: CredibilitySignals
    extracted_claims: list[ExtractedClaim]
    analysis_errors: list[str] = field(default_factory=list)


# ── Known source lists (extend as needed) ────────────────────────

KNOWN_RELIABLE_DOMAINS = {
    "thehindu.com" , "ndtv.com", "indianexpress.com" , "timesofindia.indiatimes.com", "hindustantimes.com" , "reuters.com", "apnews.com", "bhaskar.com" ,"bbc.com", "bbc.co.uk",
   "indiatoday.in", "theguardian.com", "nytimes.com", "washingtonpost.com",
    "economist.com", "nature.com", "sciencemag.org",
    "nejm.org", "who.int", "cdc.gov", "nih.gov",
    "nasa.gov", "britannica.com", "pbs.org", "npr.org"
}

KNOWN_UNRELIABLE_DOMAINS = {
    "naturalnews.com", "infowars.com", "beforeitsnews.com",
    "yournewswire.com", "worldnewsdailyreport.com",
    "empirenews.net", "theonion.com",  # satire
    "clickhole.com", "babylonbee.com",  # satire
}

SENSATIONAL_WORDS = {
    "shocking", "explosive", "bombshell", "breaking", "urgent",
    "you won't believe", "secret", "exposed", "truth revealed",
    "they don't want you to know", "mainstream media ignores",
    "doctors hate", "miracle", "hoax", "conspiracy",
}

EMOTIONAL_WORDS = {
    "outrage", "horrifying", "disgusting", "shameful", "evil",
    "corrupt", "disaster", "catastrophe", "terrifying", "insane",
    "ridiculous", "pathetic", "brilliant", "amazing", "wonderful",
    "heartbreaking", "devastating", "alarming",
}


# ── Utility helpers ──────────────────────────────────────────────

def _fetch_html(url: str, timeout: int = 15) -> Optional[str]:
    """Download raw HTML from URL with a browser-like User-Agent."""
    headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Cache-Control": "max-age=0",
}
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        return resp.text
    except Exception as exc:
        logger.warning("Failed to fetch %s: %s", url, exc)
        return None


def _extract_text_from_html(html: str) -> tuple[str, BeautifulSoup]:
    """Strip navigation/ads and return main body text."""
    soup = BeautifulSoup(html, "lxml")
    # Remove noise tags
    for tag in soup(["script", "style", "nav", "footer", "header",
                      "aside", "form", "noscript", "iframe"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    # Collapse whitespace
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, soup


def _count_outbound_links(soup: BeautifulSoup, base_domain: str) -> int:
    links = soup.find_all("a", href=True)
    external = [l for l in links
                if base_domain not in l["href"]
                and l["href"].startswith("http")]
    return len(external)


def _check_excessive_punctuation(text: str) -> bool:
    exclamation_ratio = text.count("!") / max(len(text.split()), 1)
    question_ratio = text.count("?") / max(len(text.split()), 1)
    return exclamation_ratio > 0.03 or question_ratio > 0.05


def _clickbait_score(title: str) -> float:
    """Heuristic clickbait scorer 0-1."""
    title_lower = title.lower()
    score = 0.0
    triggers = [
        (r"\b\d+\s+(?:reasons|things|ways|tips|secrets|facts)\b", 0.3),
        (r"\byou won'?t believe\b", 0.4),
        (r"\bthis is what happens when\b", 0.3),
        (r"\beveryone is (talking about|saying)\b", 0.3),
        (r"^\d+\.", 0.2),  # starts with number
        (r"\.{3}$", 0.2),  # ends with ellipsis
        (r"[A-Z]{4,}", 0.25),  # ALL CAPS word
    ]
    for pattern, weight in triggers:
        if re.search(pattern, title_lower):
            score += weight
    # Check sensational words in title
    for word in SENSATIONAL_WORDS:
        if word in title_lower:
            score += 0.15
    return min(score, 1.0)


def _emotional_language_ratio(text: str) -> float:
    words = re.findall(r"\b\w+\b", text.lower())
    if not words:
        return 0.0
    emotional_count = sum(1 for w in words if w in EMOTIONAL_WORDS)
    return emotional_count / len(words)


def _is_sensational_headline(title: str) -> bool:
    title_lower = title.lower()
    return any(word in title_lower for word in SENSATIONAL_WORDS)


def _count_citation_patterns(text: str) -> int:
    """Count references like 'according to', 'study shows', URLs in text."""
    patterns = [
        r"according to",
        r"study (?:shows|finds|reveals|suggests)",
        r"research (?:shows|indicates|suggests)",
        r"experts? (?:say|warn|predict)",
        r"reported by",
        r"cited in",
        r"https?://",
        r"\[\d+\]",          # footnote style
        r"\([\w\s]+,\s*\d{4}\)",  # APA style
    ]
    count = 0
    text_lower = text.lower()
    for p in patterns:
        count += len(re.findall(p, text_lower))
    return count


def _extract_attributed_quotes(text: str) -> float:
    """Ratio of quotes that have attribution (name said/told/wrote)."""
    all_quotes = re.findall(r'"[^"]{10,200}"', text)
    attributed = re.findall(
        r'"[^"]{10,200}"\s*,?\s*(?:said|told|wrote|stated|added|explained)',
        text, re.IGNORECASE
    )
    if not all_quotes:
        return 1.0  # No quotes; neutral
    return len(attributed) / len(all_quotes)


def _simple_sentiment(text: str) -> tuple[float, float]:
    """
    Lightweight lexicon-based sentiment (no heavy model needed here).
    Returns (polarity, subjectivity) similar to TextBlob interface.
    Use ML model in ml_credibility.py for more accuracy.
    """
    positive_words = {
        "good", "great", "excellent", "positive", "success", "benefit",
        "improve", "helpful", "effective", "strong", "best", "better",
    }
    negative_words = {
        "bad", "terrible", "awful", "negative", "failure", "harm",
        "worse", "dangerous", "weak", "worst", "corrupt", "fail",
    }
    subjective_words = {
        "I", "believe", "think", "feel", "opinion", "seems", "appears",
        "probably", "maybe", "perhaps", "allegedly", "supposedly",
    }
    words = re.findall(r"\b\w+\b", text.lower())
    if not words:
        return 0.0, 0.0
    pos = sum(1 for w in words if w in positive_words)
    neg = sum(1 for w in words if w in negative_words)
    subj = sum(1 for w in words if w in subjective_words)
    polarity = (pos - neg) / max(pos + neg, 1)
    subjectivity = min(subj / len(words) * 20, 1.0)
    return round(polarity, 3), round(subjectivity, 3)


def _flesch_kincaid_grade(text: str) -> float:
    """FK grade level without external library dependency."""
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 5]
    words = re.findall(r"\b\w+\b", text)
    syllables = sum(_count_syllables(w) for w in words)
    if not sentences or not words:
        return 0.0
    asl = len(words) / len(sentences)   # average sentence length
    asw = syllables / len(words)         # average syllables per word
    grade = 0.39 * asl + 11.8 * asw - 15.59
    return round(max(grade, 0), 1)


def _count_syllables(word: str) -> int:
    word = word.lower()
    count = len(re.findall(r"[aeiouy]+", word))
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def _extract_claims_heuristic(sentences: list[str]) -> list[ExtractedClaim]:
    """
    Rule-based claim extractor before LLM refinement.
    Identifies statistics, attributions, and strong assertions.
    """
    claims: list[ExtractedClaim] = []
    stat_pattern = re.compile(
        r"(\d+(?:\.\d+)?)\s*(%|percent|million|billion|trillion|thousand)", re.I
    )
    attribution_pattern = re.compile(
        r"(said|stated|claimed|argued|warned|predicted|announced)", re.I
    )
    assertion_pattern = re.compile(
        r"\b(is|are|was|were|has|have|will|must|should|proves?|shows?)\b", re.I
    )

    for i, sent in enumerate(sentences):
        if len(sent.split()) < 5:
            continue
        claim_type = "assertion"
        confidence = 0.4

        if stat_pattern.search(sent):
            claim_type = "statistic"
            confidence = 0.75
        elif attribution_pattern.search(sent):
            claim_type = "attribution"
            confidence = 0.65
        elif re.search(r"\bwill\b|\bpredicts?\b|\bforecast", sent, re.I):
            claim_type = "prediction"
            confidence = 0.55

        if confidence >= 0.55 or claim_type == "statistic":
            claims.append(ExtractedClaim(
                text=sent.strip(),
                sentence_index=i,
                claim_type=claim_type,
                confidence=confidence,
            ))
    return claims[:20]  # cap to top 20


# ── Main analyzer class ──────────────────────────────────────────

class ArticleAnalyzer:
    """
    Orchestrates full NLP analysis of an article.
    Designed to work with OR without heavy models (graceful degradation).
    """

    def __init__(self, use_spacy: bool = True):
        self.nlp = None
        if use_spacy:
            try:
                import spacy
                self.nlp = spacy.load("en_core_web_sm")
                logger.info("spaCy model loaded: en_core_web_sm")
            except Exception:
                logger.warning("spaCy not available; using fallback NLP.")

    # ── Public API ───────────────────────────────────────────────

    def analyze_url(self, url: str) -> ArticleAnalysisResult:
        """Full pipeline for a URL."""
        html = _fetch_html(url)
        if not html:
            return self._empty_result(url, error="Could not fetch URL")
        text, soup = _extract_text_from_html(html)
        metadata = self._build_metadata(url, soup, text)
        return self._analyze(text, metadata)

    def analyze_text(self, text: str, url: str = "") -> ArticleAnalysisResult:
        """Full pipeline for raw text (no fetching)."""
        metadata = ArticleMetadata(
            url=url,
            source_domain=urlparse(url).netloc if url else "",
            word_count=len(text.split()),
            language="en",
        )
        return self._analyze(text, metadata)

    # ── Internal pipeline ────────────────────────────────────────

    def _analyze(self, text: str, metadata: ArticleMetadata) -> ArticleAnalysisResult:
        errors: list[str] = []

        # NLP features
        try:
            nlp_features = self._extract_nlp_features(text, metadata.title)
        except Exception as exc:
            logger.error("NLP extraction failed: %s", exc)
            nlp_features = NLPFeatures()
            errors.append(f"NLP error: {exc}")

        # Credibility signals
        try:
            credibility = self._extract_credibility_signals(text, metadata)
        except Exception as exc:
            logger.error("Credibility extraction failed: %s", exc)
            credibility = CredibilitySignals()
            errors.append(f"Credibility error: {exc}")

        # Claim extraction
        try:
            claims = _extract_claims_heuristic(nlp_features.sentences)
        except Exception as exc:
            claims = []
            errors.append(f"Claim extraction error: {exc}")

        return ArticleAnalysisResult(
            raw_text=text,
            metadata=metadata,
            nlp_features=nlp_features,
            credibility_signals=credibility,
            extracted_claims=claims,
            analysis_errors=errors,
        )

    def _extract_nlp_features(self, text: str, title: str) -> NLPFeatures:
        # Sentences
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 10]

        # Named entities (spaCy if available, else regex)
        named_entities: dict[str, list[str]] = {}
        noun_chunks: list[str] = []
        if self.nlp:
            doc = self.nlp(text[:50000])  # spaCy token limit guard
            for ent in doc.ents:
                named_entities.setdefault(ent.label_, [])
                if ent.text not in named_entities[ent.label_]:
                    named_entities[ent.label_].append(ent.text)
            noun_chunks = list({chunk.text.lower() for chunk in doc.noun_chunks})[:50]
        else:
            # Fallback: simple proper-noun detection
            caps = re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b", text)
            named_entities["PROPN"] = list(set(caps))[:30]

        # Keywords (frequency-based)
        stop = {"the","a","an","is","are","was","were","be","been","being",
                "have","has","had","do","does","did","will","would","could",
                "should","may","might","shall","can","to","of","in","for",
                "on","with","at","by","from","as","or","and","but","not",
                "this","that","these","those","it","its","he","she","they"}
        words = [w.lower() for w in re.findall(r"\b[a-zA-Z]{4,}\b", text)
                 if w.lower() not in stop]
        from collections import Counter
        top_keywords = [w for w, _ in Counter(words).most_common(15)]

        # Sentiment
        sentiment, subjectivity = _simple_sentiment(text)

        return NLPFeatures(
            sentences=sentences,
            named_entities=named_entities,
            noun_chunks=noun_chunks,
            top_keywords=top_keywords,
            sentiment_score=sentiment,
            subjectivity_score=subjectivity,
            readability_grade=_flesch_kincaid_grade(text),
            clickbait_score=_clickbait_score(title),
            emotional_language_ratio=_emotional_language_ratio(text),
        )

    def _extract_credibility_signals(
        self, text: str, metadata: ArticleMetadata
    ) -> CredibilitySignals:
        domain = metadata.source_domain.lower().replace("www.", "")
        all_caps_words = re.findall(r"\b[A-Z]{4,}\b", text)
        return CredibilitySignals(
            known_reliable_source=domain in KNOWN_RELIABLE_DOMAINS,
            known_unreliable_source=domain in KNOWN_UNRELIABLE_DOMAINS,
            uses_all_caps_excessively=len(all_caps_words) > 10,
            excessive_punctuation=_check_excessive_punctuation(text),
            sensational_headline=_is_sensational_headline(metadata.title),
            quote_attribution_ratio=_extract_attributed_quotes(text),
            citation_count=_count_citation_patterns(text),
            author_verifiable=metadata.has_byline,
        )

    def _build_metadata(self, url: str, soup: BeautifulSoup, text: str) -> ArticleMetadata:
        domain = urlparse(url).netloc.replace("www.", "")

        title_tag = soup.find("title") or soup.find("h1")
        title = title_tag.get_text(strip=True) if title_tag else ""

        # Author heuristics
        author_tags = soup.find_all(
            attrs={"class": re.compile(r"author|byline|writer", re.I)}
        )
        authors = [t.get_text(strip=True) for t in author_tags[:3]]

        # Date heuristics
        date_tag = soup.find(attrs={"class": re.compile(r"date|time|publish", re.I)})
        publish_date = date_tag.get_text(strip=True) if date_tag else None

        # Image count
        images = soup.find_all("img")

        return ArticleMetadata(
            url=url,
            title=title,
            authors=authors,
            publish_date=publish_date,
            source_domain=domain,
            word_count=len(text.split()),
            has_byline=len(authors) > 0,
            has_date=publish_date is not None,
            has_sources_cited=_count_citation_patterns(text) > 2,
            image_count=len(images),
        )

    def _empty_result(self, url: str, error: str = "") -> ArticleAnalysisResult:
        return ArticleAnalysisResult(
            raw_text="",
            metadata=ArticleMetadata(url=url),
            nlp_features=NLPFeatures(),
            credibility_signals=CredibilitySignals(),
            extracted_claims=[],
            analysis_errors=[error],
        )