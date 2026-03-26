#!/usr/bin/env python3
"""One-shot: generate a briefing for a company (requires OPENAI_API_KEY + TAVILY_API_KEY)."""
from __future__ import annotations

import argparse
import json
import sys

from agent import ClientMeetAgent


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate client meeting briefing")
    parser.add_argument("company", help='Company name, e.g. "Egon Zehnder"')
    parser.add_argument(
        "--variant",
        default="signal_scoring",
        choices=[
            "signal_scoring",
            "meeting_prep",
            "timeline_first",
            "theme_shift",
            "evidence_strict",
        ],
        help="Prompt variant to use for social-media-first analysis",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run all 5 prompt variants and print evaluation",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON with briefing, sources metadata, retrieved_at",
    )
    args = parser.parse_args()

    try:
        agent = ClientMeetAgent()
        if args.compare:
            comparison = agent.compare_prompt_variants(args.company.strip())
            if args.json:
                print(json.dumps(comparison, ensure_ascii=False, indent=2))
            else:
                print(comparison["evaluation"])
            return
        result = agent.generate_briefing(args.company.strip(), prompt_variant=args.variant)
    except ValueError as e:
        print(e, file=sys.stderr)
        print(
            "\nCreate a .env file in this folder with OPENAI_API_KEY and TAVILY_API_KEY "
            "(see .env.example). Use: cp .env.example .env",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.json:
        out = {
            "briefing_markdown": result["briefing_markdown"],
            "summary_markdown": result["summary_markdown"],
            "report_markdown": result["report_markdown"],
            "retrieved_at": result["retrieved_at"],
            "prompt_variant": result["prompt_variant"],
            "sources": [
                {"title": s.get("title"), "url": s.get("url")} for s in result["sources"][:50]
            ],
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(result["summary_markdown"])
        print("\n\n## Structured Social Dynamics Report\n")
        print(result["report_markdown"])
        print(
            "\n---\nVariant:",
            result["prompt_variant"],
            "| Sources:",
            len(result["sources"]),
            "| Retrieved:",
            result["retrieved_at"],
        )


if __name__ == "__main__":
    main()
