from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from tavily import TavilyClient
from tavily.errors import InvalidAPIKeyError

# Load .env from the project directory (same folder as this file), not only CWD.
# Streamlit may start with a different working directory, which broke API keys before.
_env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(_env_path)

# Cap context size so OpenAI / long prompts do not fail on every variant.
_MAX_CONTEXT_CHARS = int(os.getenv("AGENT_MAX_CONTEXT_CHARS", "100000"))


class ClientMeetAgent:
    """Research agent for company meeting prep and social media insights."""

    def __init__(self) -> None:
        tavily_key = (os.getenv("TAVILY_API_KEY") or "").strip()
        # Default to Gemini so OpenAI quota/billing is not required.
        provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
        healthcheck_enabled = os.getenv("OPENAI_HEALTHCHECK", "1").lower() in {"1", "true", "yes"}
        healthcheck_timeout = float(os.getenv("OPENAI_HEALTHCHECK_TIMEOUT", "8"))

        self._provider = provider
        self._healthcheck_enabled = healthcheck_enabled
        self._healthcheck_timeout = healthcheck_timeout
        self._provider_health_checked = False
        self._provider_health_ok = False
        self._provider_health_error = ""

        if provider == "gemini":
            gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not gemini_key:
                raise ValueError(
                    f"GEMINI_API_KEY or GOOGLE_API_KEY is missing. Add it to {_env_path} "
                    "when LLM_PROVIDER=gemini."
                )
            gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
            self.llm: BaseChatModel = ChatGoogleGenerativeAI(
                model=gemini_model,
                google_api_key=gemini_key,
                temperature=0,
            )
            self._gemini_key = gemini_key
            self._openai_key = ""
        else:
            openai_key = os.getenv("OPENAI_API_KEY")
            if not openai_key:
                raise ValueError(
                    f"OPENAI_API_KEY is missing. Add it to {_env_path} or your environment, "
                    "or set LLM_PROVIDER=gemini with GEMINI_API_KEY."
                )
            model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            openai_timeout = float(os.getenv("OPENAI_TIMEOUT", "120"))
            openai_retries = int(os.getenv("OPENAI_MAX_RETRIES", "2"))
            self.llm = ChatOpenAI(
                model=model_name,
                temperature=0,
                timeout=openai_timeout,
                max_retries=openai_retries,
            )
            self._openai_key = openai_key
            self._gemini_key = ""

        if tavily_key:
            self.search_client = TavilyClient(api_key=tavily_key)
        else:
            self.search_client = None
        self.prompt_variants = {
            "timeline_first": "Prioritize recency, timeline changes, and month-over-month narrative shifts.",
            "theme_shift": "Prioritize topic clusters and shifts in messaging between recent and older posts.",
            "signal_scoring": "Prioritize confidence and impact scoring for each key social signal.",
            "meeting_prep": "Prioritize client-meeting-ready insights and practical talking points.",
            "evidence_strict": "Only include claims that can be directly tied to explicit URLs/snippets.",
        }

    def _run_search(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        if self.search_client is None:
            return []
        try:
            response = self.search_client.search(
                query=query,
                search_depth="advanced",
                max_results=max_results,
                include_answer=False,
                include_raw_content=False,
                timeout=10,
            )
            return response.get("results", [])
        except InvalidAPIKeyError:
            # Graceful fallback for invalid Tavily keys.
            return []
        except Exception:
            # Graceful fallback for network/DNS/transient search failures.
            return []

    @staticmethod
    def _dedupe_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen_urls: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for item in results:
            url = (item.get("url") or "").strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            deduped.append(item)
        return deduped

    def _collect_context(self, company_name: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        company_queries = [
            f"{company_name} company overview headquarters size mission",
            f"{company_name} recent news acquisition partnership expansion",
            f"{company_name} official website about company profile",
        ]
        social_queries = [
            f"{company_name} site:linkedin.com/company OR site:linkedin.com/posts recent",
            f"{company_name} site:x.com OR site:twitter.com recent posts",
            f"{company_name} site:youtube.com channel latest videos",
            f"{company_name} site:instagram.com official account posts",
            f"{company_name} site:facebook.com official page posts",
        ]

        company_results: list[dict[str, Any]] = []
        social_results: list[dict[str, Any]] = []

        for query in company_queries:
            company_results.extend(self._run_search(query, max_results=5))

        for query in social_queries:
            social_results.extend(self._run_search(query, max_results=5))

        return self._dedupe_results(company_results), self._dedupe_results(social_results)

    def _check_provider_health(self) -> tuple[bool, str]:
        """
        Lightweight reachability check (no chat completion tokens for OpenAI).
        Gemini uses the public models list endpoint with your API key.
        """
        if not self._healthcheck_enabled:
            return True, "health-check disabled"
        if self._provider_health_checked:
            return self._provider_health_ok, self._provider_health_error

        try:
            if self._provider == "gemini":
                resp = requests.get(
                    "https://generativelanguage.googleapis.com/v1/models",
                    params={"key": self._gemini_key},
                    timeout=self._healthcheck_timeout,
                )
            else:
                resp = requests.get(
                    "https://api.openai.com/v1/models",
                    headers={"Authorization": f"Bearer {self._openai_key}"},
                    timeout=self._healthcheck_timeout,
                )
            if resp.status_code == 200:
                self._provider_health_ok = True
                self._provider_health_error = ""
            else:
                self._provider_health_ok = False
                self._provider_health_error = f"HTTP {resp.status_code}: {resp.text[:400]}"
        except Exception as exc:
            self._provider_health_ok = False
            self._provider_health_error = str(exc)

        self._provider_health_checked = True
        return self._provider_health_ok, self._provider_health_error

    @staticmethod
    def _results_to_context(
        company_results: list[dict[str, Any]], social_results: list[dict[str, Any]]
    ) -> str:
        lines: list[str] = []
        lines.append("Company Research Results:")
        for idx, item in enumerate(company_results, start=1):
            title = item.get("title", "Untitled")
            url = item.get("url", "")
            content = item.get("content", "")
            lines.append(f"{idx}. {title}\nURL: {url}\nSnippet: {content}\n")

        lines.append("\nSocial Media Research Results:")
        for idx, item in enumerate(social_results, start=1):
            title = item.get("title", "Untitled")
            url = item.get("url", "")
            content = item.get("content", "")
            lines.append(f"{idx}. {title}\nURL: {url}\nSnippet: {content}\n")
        return "\n".join(lines)

    @staticmethod
    def _truncate_context(text: str, max_chars: int = _MAX_CONTEXT_CHARS) -> str:
        if len(text) <= max_chars:
            return text
        return text[: max_chars] + "\n\n[... context truncated for API limits ...]"

    def _build_social_prompt(
        self, company_name: str, context: str, retrieved_at: str, prompt_variant: str
    ) -> str:
        variant_instruction = self.prompt_variants[prompt_variant]
        return f"""
You are a senior client-meeting preparation analyst.

Task:
Create a social-media-first company briefing for "{company_name}" using only the provided search context.
Primary emphasis must be on social media activity and company dynamics inferred from that activity.
If information is uncertain, say "Not verified".
Do not fabricate facts.

Variant focus:
{variant_instruction}

Output requirements:
1) Use English only.
2) Use Markdown.
3) Do NOT include sections named "Key Leadership" or "Products and Services".
4) Produce TWO deliverables in this order:
   A) "Executive Social Summary" (6-10 bullets)
   B) "Structured Social Dynamics Report" with these exact sections:
      - Company Overview
      - Recent News
      - Social Media Presence
      - Latest Social Media Posts
      - Social Media Insights
      - Meeting Talking Points
      - Confidence Note
5) In "Latest Social Media Posts", include a table with columns:
   Platform | Estimated Post Date | Summary | URL
   Include up to 8 rows.
6) In "Social Media Insights", include:
   - Key themes
   - Messaging tone
   - Content mix
   - Posting cadence
   - Evidence-backed strategic signals
7) Keep the output practical for business meetings.

Retrieved at: {retrieved_at}

Search context:
{context}
"""

    @staticmethod
    def _split_outputs(full_markdown: str) -> tuple[str, str]:
        marker = "## Structured Social Dynamics Report"
        if marker in full_markdown:
            parts = full_markdown.split(marker, 1)
            summary = parts[0].strip()
            report = f"{marker}\n{parts[1].strip()}".strip()
            return summary, report
        return full_markdown.strip(), full_markdown.strip()

    def _generate_with_context(
        self,
        company_name: str,
        prompt_variant: str,
        company_results: list[dict[str, Any]],
        social_results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        ok, err = self._check_provider_health()
        if not ok:
            label = "Gemini" if self._provider == "gemini" else "OpenAI"
            raise RuntimeError(f"{label} API is unreachable: {err}")

        raw_context = self._results_to_context(company_results, social_results)
        context = self._truncate_context(raw_context)
        retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        prompt = self._build_social_prompt(company_name, context, retrieved_at, prompt_variant)
        try:
            response = self.llm.invoke(prompt)
        except Exception as exc:
            msg = str(exc).lower()
            if "timed out" in msg or "timeout" in msg:
                hint = (
                    "Try increasing OPENAI_TIMEOUT or reducing AGENT_MAX_CONTEXT_CHARS."
                    if self._provider != "gemini"
                    else "Try reducing AGENT_MAX_CONTEXT_CHARS or switching GEMINI_MODEL to a faster model."
                )
                raise RuntimeError(f"LLM request timed out. {hint}") from exc
            # OpenAI billing / quota (raw API errors still contain these strings)
            if self._provider == "openai" and any(
                s in msg
                for s in (
                    "insufficient_quota",
                    "429",
                    "exceeded your current quota",
                    "check your plan and billing",
                )
            ):
                raise RuntimeError(
                    "OpenAI quota or billing issue (429). Either add billing at "
                    "https://platform.openai.com/account/billing "
                    "or switch to Gemini: set LLM_PROVIDER=gemini and GEMINI_API_KEY (or GOOGLE_API_KEY) "
                    f"in {_env_path.name}, then restart Streamlit."
                ) from exc
            if "insufficient_quota" in msg or "resource exhausted" in msg or "quota" in msg:
                if self._provider == "gemini":
                    raise RuntimeError(
                        "Gemini quota or rate limit hit. Check Google AI Studio billing/limits "
                        "or wait and retry."
                    ) from exc
                raise RuntimeError(
                    "OpenAI quota exceeded (429 insufficient_quota). Check your OpenAI billing/plan."
                ) from exc
            if "429" in msg and self._provider == "gemini":
                raise RuntimeError(
                    "Gemini returned 429 (rate limit or quota). Retry later or check API limits."
                ) from exc
            raise
        briefing = getattr(response, "content", None) or str(response)
        summary_markdown, report_markdown = self._split_outputs(briefing)
        sources = company_results + social_results
        return {
            "briefing_markdown": briefing,
            "summary_markdown": summary_markdown,
            "report_markdown": report_markdown,
            "sources": sources,
            "retrieved_at": retrieved_at,
            "prompt_variant": prompt_variant,
        }

    def generate_briefing(self, company_name: str, prompt_variant: str = "signal_scoring") -> dict[str, Any]:
        if prompt_variant not in self.prompt_variants:
            raise ValueError(
                f"Unknown prompt_variant '{prompt_variant}'. Valid values: {', '.join(self.prompt_variants)}"
            )
        company_results, social_results = self._collect_context(company_name)
        return self._generate_with_context(
            company_name=company_name,
            prompt_variant=prompt_variant,
            company_results=company_results,
            social_results=social_results,
        )

    def compare_prompt_variants(self, company_name: str) -> dict[str, Any]:
        results: dict[str, Any] = {}
        failures: dict[str, str] = {}
        company_results, social_results = self._collect_context(company_name)
        for variant in self.prompt_variants:
            try:
                result = self._generate_with_context(
                    company_name=company_name,
                    prompt_variant=variant,
                    company_results=company_results,
                    social_results=social_results,
                )
                results[variant] = {
                    "summary_markdown": result["summary_markdown"],
                    "report_markdown": result["report_markdown"],
                    "sources_count": len(result["sources"]),
                    "retrieved_at": result["retrieved_at"],
                }
            except Exception as exc:
                failures[variant] = str(exc)

        if not results:
            lines = [
                "Prompt comparison could not complete because all variants failed.",
                "Common fixes:",
                f"- **Recommended:** set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) in `{_env_path.name}` — no OpenAI billing required.",
                "- Optional: `TAVILY_API_KEY` for web search snippets (better briefings). Without it, search context is empty.",
                "- Only if you use OpenAI: set `LLM_PROVIDER=openai`, `OPENAI_API_KEY`, and valid billing — `429 insufficient_quota` means OpenAI credits/billing, not this app.",
                "- Use a valid `GEMINI_MODEL` (e.g. `gemini-2.0-flash`) or `OPENAI_MODEL` (e.g. `gpt-4o-mini`).",
                "- Restart Streamlit after editing `.env` (or clear session state).",
                "- Check network / VPN if API calls time out.",
                "",
                "Per-variant errors:",
            ]
            for k, v in failures.items():
                lines.append(f"- **{k}**: `{v}`")
            return {
                "variant_results": {},
                "evaluation": "\n".join(lines),
                "recommended_default": "signal_scoring",
                "failures": failures,
            }

        # Judge prompt: use short excerpts only so the evaluation call does not exceed limits or time out.
        eval_excerpts: dict[str, str] = {}
        excerpt_len = int(os.getenv("COMPARE_JUDGE_EXCERPT_CHARS", "3500"))
        for name, data in results.items():
            combined = (data.get("summary_markdown") or "") + "\n" + (data.get("report_markdown") or "")
            eval_excerpts[name] = combined[:excerpt_len] + (
                "\n...[truncated]..." if len(combined) > excerpt_len else ""
            )

        eval_prompt = f"""
You are evaluating prompt variants for social-media-first company meeting insights.
Score each variant from 1-10 on:
- Insight quality
- Evidence grounding
- Recency handling
- Noise control
- Meeting usefulness

Return JSON with this shape:
{{
  "scores": {{
    "timeline_first": {{"insight_quality":0,"evidence_grounding":0,"recency_handling":0,"noise_control":0,"meeting_usefulness":0,"total":0}},
    "theme_shift": ...,
    "signal_scoring": ...,
    "meeting_prep": ...,
    "evidence_strict": ...
  }},
  "recommended_default": "one_of_variants",
  "reasoning": "short explanation"
}}

Variant excerpts (truncated for evaluation):
{json.dumps(eval_excerpts, ensure_ascii=False, indent=2)}
"""
        try:
            eval_response = self.llm.invoke(eval_prompt)
            raw_eval = getattr(eval_response, "content", None) or str(eval_response)
            return {
                "variant_results": results,
                "evaluation": raw_eval,
                "recommended_default": "signal_scoring",
                "failures": failures,
            }
        except Exception as exc:
            fallback_eval = (
                "Evaluation fallback used because judge call failed.\n"
                "Recommended default: signal_scoring\n"
                "Reason: confidence/impact scoring best matches pre-meeting prioritization.\n"
                f"Judge error: {exc}"
            )
            return {
                "variant_results": results,
                "evaluation": fallback_eval,
                "recommended_default": "signal_scoring",
                "failures": failures,
            }

    def answer_follow_up(
        self,
        company_name: str,
        question: str,
        briefing_markdown: str,
        chat_history: list[dict[str, str]],
    ) -> str:
        follow_up_results = self._run_search(f"{company_name} {question}", max_results=6)
        follow_up_context = self._results_to_context([], self._dedupe_results(follow_up_results))

        history_lines = []
        for message in chat_history[-8:]:
            role = message.get("role", "user")
            content = message.get("content", "")
            history_lines.append(f"{role.upper()}: {content}")

        prompt = f"""
You are a client meeting copilot.
Answer the user's follow-up question with high signal and no fluff.
Use the existing briefing + fresh search context.
If unsure, say what is not confirmed.

Company: {company_name}
Question: {question}

Existing briefing:
{briefing_markdown}

Recent chat history:
{chr(10).join(history_lines)}

Fresh search context:
{follow_up_context}
"""
        ans = self.llm.invoke(prompt)
        return getattr(ans, "content", None) or str(ans)
