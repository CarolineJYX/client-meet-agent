from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from agent import ClientMeetAgent

_ENV_PATH = Path(__file__).resolve().parent / ".env"


def _reload_env() -> None:
    """Reload `.env` on each run so edits apply without restarting the Streamlit process."""
    load_dotenv(_ENV_PATH, override=True)


def _llm_config_signature() -> str:
    """Invalidate cached agent when LLM-related env changes."""
    _reload_env()

    def _fp(var: str) -> str:
        v = os.getenv(var) or ""
        if not v:
            return ""
        return hashlib.sha256(v.encode()).hexdigest()[:16]

    return "|".join(
        [
            os.getenv("LLM_PROVIDER", "gemini") or "gemini",
            os.getenv("GEMINI_MODEL", "") or "",
            os.getenv("OPENAI_MODEL", "") or "",
            _fp("GEMINI_API_KEY"),
            _fp("GOOGLE_API_KEY"),
            _fp("OPENAI_API_KEY"),
        ]
    )


st.set_page_config(page_title="Client Meet Agent", page_icon=":briefcase:", layout="wide")

_reload_env()
st.title("Client Meet Agent")
_llm = os.getenv("LLM_PROVIDER", "gemini").strip().lower() or "gemini"
st.caption(
    f"Generate company background + social media insights, then ask follow-up questions. "
    f"(LLM: {_llm})"
)


def _init_state() -> None:
    if "agent" not in st.session_state:
        st.session_state.agent = None
    if "briefing_markdown" not in st.session_state:
        st.session_state.briefing_markdown = ""
    if "summary_markdown" not in st.session_state:
        st.session_state.summary_markdown = ""
    if "report_markdown" not in st.session_state:
        st.session_state.report_markdown = ""
    if "sources" not in st.session_state:
        st.session_state.sources = []
    if "company_name" not in st.session_state:
        st.session_state.company_name = ""
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    if "variant_eval" not in st.session_state:
        st.session_state.variant_eval = ""
    if "variant_failures" not in st.session_state:
        st.session_state.variant_failures = {}
    if "briefing_retrieved_at" not in st.session_state:
        st.session_state.briefing_retrieved_at = ""
    if "briefing_prompt_variant" not in st.session_state:
        st.session_state.briefing_prompt_variant = ""


def _get_agent() -> ClientMeetAgent:
    sig = _llm_config_signature()
    if st.session_state.agent is None or st.session_state.get("_llm_sig") != sig:
        st.session_state.agent = ClientMeetAgent()
        st.session_state._llm_sig = sig
    return st.session_state.agent


def _briefing_export_text() -> str:
    """Plain text for copy/download (summary + report, or full raw briefing)."""
    sm = (st.session_state.summary_markdown or "").strip()
    rm = (st.session_state.report_markdown or "").strip()
    full = (st.session_state.briefing_markdown or "").strip()
    if sm and rm:
        return f"{sm}\n\n{rm}"
    if full:
        return full
    return sm or rm


def _briefing_markdown_for_cloud() -> str:
    """
    Single .md file suitable for importing into Feishu / Notion / 语雀 / Obsidian / Google Docs (paste).
    """
    company = (st.session_state.company_name or "Company").strip()
    body = _briefing_export_text()
    variant = (st.session_state.briefing_prompt_variant or "—").strip()
    retrieved = (st.session_state.briefing_retrieved_at or "").strip()
    if not retrieved:
        retrieved = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines: list[str] = [
        "---",
        f'title: "Client meeting briefing — {company}"',
        f"generated_utc: {retrieved}",
        f'prompt_variant: "{variant}"',
        "export: cloud-doc-markdown",
        "---",
        "",
        f"# Client meeting briefing: {company}",
        "",
        f"- **Generated (UTC):** {retrieved}",
        f"- **Prompt variant:** `{variant}`",
        "",
        "---",
        "",
        body.strip(),
        "",
        "---",
        "",
        "## Sources (for traceability)",
        "",
    ]
    sources: list[dict[str, Any]] = st.session_state.sources or []
    if not sources:
        lines.append("_No URLs collected (e.g. search unavailable)._")
    else:
        for idx, s in enumerate(sources[:50], start=1):
            title = (s.get("title") or "Link").strip()
            url = (s.get("url") or "").strip()
            if url:
                lines.append(f"{idx}. [{title}]({url})")
            else:
                lines.append(f"{idx}. {title}")
    lines.append("")
    return "\n".join(lines)


def _render_sources(sources: list[dict[str, Any]]) -> None:
    st.subheader("Sources")
    if not sources:
        st.info("No sources collected yet.")
        return
    for idx, source in enumerate(sources[:30], start=1):
        title = source.get("title", "Untitled")
        url = source.get("url", "")
        st.markdown(f"{idx}. [{title}]({url})")


_init_state()

left_col, right_col = st.columns([1.2, 1], gap="large")

with left_col:
    st.subheader("1) Generate Briefing")
    company_input = st.text_input(
        "Company name",
        value=st.session_state.company_name,
        placeholder="Example: Egon Zehnder",
    )
    variant_options = [
        "signal_scoring",
        "meeting_prep",
        "timeline_first",
        "theme_shift",
        "evidence_strict",
    ]
    selected_variant = st.selectbox(
        "Prompt variant",
        options=variant_options,
        index=0,
        help="Default: signal_scoring (confidence/impact scoring). Change if you prefer another style.",
    )
    generate_clicked = st.button("Generate briefing", type="primary", use_container_width=True)
    compare_clicked = st.button("Compare 5 prompt variants", use_container_width=True)

    if generate_clicked:
        if not company_input.strip():
            st.warning("Please enter a company name.")
        else:
            st.session_state.company_name = company_input.strip()
            st.session_state.chat_messages = []
            with st.spinner("Researching company and social media activity..."):
                try:
                    agent = _get_agent()
                    result = agent.generate_briefing(
                        st.session_state.company_name, prompt_variant=selected_variant
                    )
                    st.session_state.briefing_markdown = result["briefing_markdown"]
                    st.session_state.summary_markdown = result["summary_markdown"]
                    st.session_state.report_markdown = result["report_markdown"]
                    st.session_state.sources = result["sources"]
                    st.session_state.briefing_retrieved_at = result.get("retrieved_at", "")
                    st.session_state.briefing_prompt_variant = selected_variant
                    st.session_state.variant_eval = ""
                    st.success("Briefing generated.")
                except Exception as exc:
                    st.error(f"Failed to generate briefing: {exc}")

    if compare_clicked:
        if not company_input.strip():
            st.warning("Please enter a company name.")
        else:
            st.session_state.company_name = company_input.strip()
            with st.spinner("Running all 5 prompt variants and evaluating quality..."):
                try:
                    agent = _get_agent()
                    comparison = agent.compare_prompt_variants(st.session_state.company_name)
                    st.session_state.variant_eval = comparison["evaluation"]
                    st.session_state.variant_failures = comparison.get("failures") or {}
                    if comparison.get("variant_results"):
                        st.success("Prompt comparison finished.")
                    else:
                        st.warning("All prompt variants failed — see details below.")
                except Exception as exc:
                    st.error(f"Prompt comparison failed: {exc}")

    if st.session_state.summary_markdown:
        st.subheader("Executive Social Summary")
        st.markdown(st.session_state.summary_markdown)

    if st.session_state.report_markdown:
        st.subheader("Structured Social Dynamics Report")
        st.markdown(st.session_state.report_markdown)

    if st.session_state.briefing_markdown:
        export_txt = _briefing_export_text()
        cloud_md = _briefing_markdown_for_cloud()
        safe_name = "".join(c if c.isalnum() or c in " -_" else "_" for c in st.session_state.company_name)
        safe_name = (safe_name.strip() or "briefing")[:80]
        st.subheader("Copy / export")
        st.caption(
            "**一般不用重启**：保存 `app.py` 后 Streamlit 会自动重载。若界面异常或改了 `.env`，再手动重启一次即可。"
        )
        st.caption(
            "若上方 Markdown 不好选中，用下方文本框：**Cmd+A / Ctrl+A** 全选后复制。"
        )
        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                label="Download: report only (.md)",
                data=export_txt.encode("utf-8"),
                file_name=f"{safe_name}-briefing-body.md",
                mime="text/markdown; charset=utf-8",
                use_container_width=True,
                help="正文 only，适合只要分析内容。",
            )
        with c2:
            st.download_button(
                label="Download: cloud doc (.md)",
                data=cloud_md.encode("utf-8"),
                file_name=f"{safe_name}-briefing-cloud.md",
                mime="text/markdown; charset=utf-8",
                use_container_width=True,
                help="含标题、时间、prompt、正文与 Sources，适合导入飞书/Notion/语雀等或粘贴到云文档。",
            )
        export_mode = st.radio(
            "Text box content",
            ("Cloud doc Markdown (recommended for 云文档)", "Report body only"),
            horizontal=True,
            label_visibility="collapsed",
        )
        box_value = cloud_md if export_mode.startswith("Cloud") else export_txt
        st.text_area(
            "Select all and copy",
            value=box_value,
            height=420,
            help="与上方下载按钮对应内容一致。",
        )

    if st.session_state.variant_eval:
        with st.expander("Prompt Variant Evaluation (5 variants)", expanded=False):
            st.markdown(st.session_state.variant_eval)
            st.text_area(
                "Evaluation (copy here)",
                value=st.session_state.variant_eval,
                height=260,
                help="Copy the judge output from this box if markdown is hard to select.",
            )
            if st.session_state.variant_failures:
                st.subheader("Variant errors (if any)")
                for vk, verr in st.session_state.variant_failures.items():
                    st.code(f"{vk}: {verr}", language="text")

with right_col:
    st.subheader("2) Ask Follow-Up Questions")
    if not st.session_state.briefing_markdown:
        st.info("Generate a briefing first, then ask follow-up questions.")
    else:
        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        question = st.chat_input("Ask a question about this company...")
        if question:
            st.session_state.chat_messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        agent = _get_agent()
                        answer = agent.answer_follow_up(
                            company_name=st.session_state.company_name,
                            question=question,
                            briefing_markdown=st.session_state.briefing_markdown,
                            chat_history=st.session_state.chat_messages,
                        )
                    except Exception as exc:
                        answer = f"Unable to answer right now: {exc}"
                    st.markdown(answer)
            st.session_state.chat_messages.append({"role": "assistant", "content": answer})

    with st.expander("Show research sources", expanded=False):
        _render_sources(st.session_state.sources)
