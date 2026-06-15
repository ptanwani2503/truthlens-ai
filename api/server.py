"""

Endpoints:
  POST /analyze/url    — analyze an article by URL
  POST /analyze/text   — analyze raw text
  GET  /health         — health check
  GET  /report/{id}    — retrieve a cached report

Run with:
  uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from typing import Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl

# ── Add parent dir to path so imports work ───────────────────────
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.pipeline import FactCheckPipeline, FactCheckReport

logger = logging.getLogger(__name__)

# ── App setup ────────────────────────────────────────────────────

app = FastAPI(
    title="FactCheck AI API",
    description=(
        "AI-powered article credibility analysis and summarization. "
        "Combines NLP, ML, and LLM to assess trustworthiness."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory report cache (use Redis in production) ─────────────
_report_cache: dict[str, dict] = {}
_pipeline: Optional[FactCheckPipeline] = None


def get_pipeline() -> FactCheckPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = FactCheckPipeline.from_env(
            use_transformer=os.environ.get("USE_TRANSFORMER", "0") == "1",
            use_spacy=os.environ.get("USE_SPACY", "1") == "1",
        )
    return _pipeline


# ── Request / Response models ─────────────────────────────────────

class AnalyzeURLRequest(BaseModel):
    url: str
    check_claims: bool = True
    detect_bias: bool = True


class AnalyzeTextRequest(BaseModel):
    text: str
    url: Optional[str] = ""
    check_claims: bool = True
    detect_bias: bool = True


class AnalysisResponse(BaseModel):
    report_id: str
    status: str
    credibility_score: float
    credibility_verdict: str
    recommended_action: str
    headline_summary: str
    processing_time_seconds: float
    # Full report available at GET /report/{report_id}


# ── Endpoints ─────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "timestamp": time.time()}


@app.post("/analyze/url", response_model=AnalysisResponse)
def analyze_url(req: AnalyzeURLRequest):
    """Analyze an article from a URL."""
    pipeline = get_pipeline()
    try:
        report = pipeline.run_url(str(req.url))
    except Exception as exc:
        logger.error("Pipeline error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    report_id = _cache_report(report)
    return _to_response(report_id, report)


@app.post("/analyze/text", response_model=AnalysisResponse)
def analyze_text(req: AnalyzeTextRequest):
    """Analyze raw article text."""
    if len(req.text.strip()) < 50:
        raise HTTPException(status_code=400, detail="Text too short (min 50 chars)")
    pipeline = get_pipeline()
    try:
        report = pipeline.run_text(req.text, url=req.url or "")
    except Exception as exc:
        logger.error("Pipeline error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    report_id = _cache_report(report)
    return _to_response(report_id, report)


@app.get("/report/{report_id}")
def get_report(report_id: str):
    """Retrieve the full report by ID."""
    if report_id not in _report_cache:
        raise HTTPException(status_code=404, detail="Report not found")
    return _report_cache[report_id]


@app.get("/report/{report_id}/markdown")
def get_report_markdown(report_id: str):
    """Retrieve the report as Markdown text."""
    if report_id not in _report_cache:
        raise HTTPException(status_code=404, detail="Report not found")
    from core.pipeline import FactCheckReport
    report = FactCheckReport(**_report_cache[report_id])
    return {"markdown": report.to_markdown()}


# ── Helpers ──────────────────────────────────────────────────────

def _cache_report(report: FactCheckReport) -> str:
    key = hashlib.md5((report.url + report.analysis_timestamp).encode()).hexdigest()[:12]
    _report_cache[key] = report.to_dict()
    return key


def _to_response(report_id: str, report: FactCheckReport) -> AnalysisResponse:
    return AnalysisResponse(
        report_id=report_id,
        status="complete",
        credibility_score=report.credibility_score,
        credibility_verdict=report.credibility_verdict,
        recommended_action=report.recommended_action,
        headline_summary=report.headline_summary,
        processing_time_seconds=report.processing_time_seconds,
    )


# ── Dev runner ────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.server:app", host="0.0.0.0", port=8000, reload=True)