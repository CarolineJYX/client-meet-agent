# Client Meet Agent

Client Meet Agent is a lightweight web app for preparing company meeting briefings.

It can:
- Generate a social-media-first company dynamics report
- Detect which social platforms the company uses
- Pull recent social post references and summarize them
- Produce social-media-based insights for meeting prep
- Answer follow-up questions in a chat panel

## Setup

On macOS with Homebrew Python, use a **virtual environment** (system `pip install` may be blocked):

```bash
cd /path/to/324
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create your `.env` file from `.env.example` and add keys:

```bash
cp .env.example .env
```

**Default LLM:** Google Gemini (`LLM_PROVIDER` defaults to `gemini`). Set `GEMINI_API_KEY` or `GOOGLE_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey). Optional: `GEMINI_MODEL` (default `gemini-2.0-flash`).

**Optional web search:** `TAVILY_API_KEY` — free tier at [tavily.com](https://tavily.com). Without it, briefings still run but search snippets are empty (less grounded).

**OpenAI instead:** set `LLM_PROVIDER=openai` and `OPENAI_API_KEY`. You need active billing/credits; `429 insufficient_quota` means OpenAI account quota/billing, not this app.

## Run (web UI)

```bash
source .venv/bin/activate
streamlit run app.py
```

Open the local URL shown in your terminal.

## Run (one-shot briefing in the terminal)

```bash
source .venv/bin/activate
python run_briefing.py "Egon Zehnder"
```

Optional flags:
- `--variant signal_scoring|meeting_prep|timeline_first|theme_shift|evidence_strict` (default: `signal_scoring`)
- `--compare` to run all 5 variants and get an evaluation
- `--json` for machine-readable output including source URLs

Examples:

```bash
python run_briefing.py "Egon Zehnder" --variant evidence_strict
python run_briefing.py "Egon Zehnder" --compare
python run_briefing.py "Egon Zehnder" --json
```

## Notes

- Social feeds often require login, so post recency is best-effort from public indexed data.
- Reports are English-only and social-media-first.
- `Key Leadership` and `Products and Services` sections are intentionally excluded.
