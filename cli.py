"""
──────
Command-line interface for FactCheck AI.

Usage examples:
  python cli.py url https://example.com/article
  python cli.py text article.txt
  python cli.py text article.txt --json output/report.json
  python cli.py url https://example.com --no-bias --no-claims
"""

import argparse
import logging
import os
import sys

# ── Logging setup ─────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))
from core.pipeline import FactCheckPipeline


def main():
    parser = argparse.ArgumentParser(
        description="FactCheck AI — Article credibility analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py url https://apnews.com/article/...
  python cli.py text my_article.txt
  python cli.py url https://example.com --json reports/output.json
  python cli.py text article.txt --no-bias --no-claims
        """,
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # ── url subcommand ────────────────────────────────────────────
    url_parser = subparsers.add_parser("url", help="Analyze an article from a URL")
    url_parser.add_argument("url", help="Article URL")
    _add_common_args(url_parser)

    # ── text subcommand ───────────────────────────────────────────
    text_parser = subparsers.add_parser("text", help="Analyze a local text file")
    text_parser.add_argument("file", help="Path to .txt file containing article text")
    _add_common_args(text_parser)

    args = parser.parse_args()

    # ── Build pipeline ────────────────────────────────────────────
    api_key = ""  

    pipeline = FactCheckPipeline(
        anthropic_api_key=api_key,
        use_transformer=args.transformer,
        check_claims=not args.no_claims,
        detect_bias=not args.no_bias,
    )

    # ── Run analysis ──────────────────────────────────────────────
    print(f"\n🔍 Analyzing article…\n")

    if args.command == "url":
        report = pipeline.run_url(args.url)
    else:
        if not os.path.isfile(args.file):
            print(f"❌ File not found: {args.file}")
            sys.exit(1)
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
        report = pipeline.run_text(text)

    # ── Output ────────────────────────────────────────────────────
    print(report.to_markdown())

    if args.json:
        report.save_json(args.json)
        print(f"\n💾 JSON report saved to: {args.json}")

    # ── Summary line ──────────────────────────────────────────────
    color_map = {"green": "🟢", "yellow": "🟡", "orange": "🟠", "red": "🔴"}
    icon = color_map.get(report.credibility_color, "⚪")
    print(f"\n{icon} Final Score: {report.credibility_score}/100 — {report.credibility_verdict}")
    print(f"📋 Action: {report.recommended_action}")
    print(f"⏱  Time: {report.processing_time_seconds}s")


def _add_common_args(p: argparse.ArgumentParser):
    p.add_argument(
        "--json", metavar="PATH",
        help="Save full JSON report to this file path"
    )
    p.add_argument(
        "--no-claims", action="store_true",
        help="Skip claim-by-claim fact checking"
    )
    p.add_argument(
        "--no-bias", action="store_true",
        help="Skip bias detection"
    )
    p.add_argument(
        "--transformer", action="store_true",
        help="Use zero-shot transformer model (requires ~1.6GB download)"
    )


if __name__ == "__main__":
    main()