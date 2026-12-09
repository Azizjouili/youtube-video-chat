# 🎬 YouTube Video Chat

Chat with any YouTube video and get answers **cited to the exact second** — every
claim links to the moment in the video where it was said. Built as a hands-on study
of modern agentic RAG: a multi-tool agent that chooses how to search, verifies its
own answers, and never does timestamp math it could get wrong.

> Paste a URL → the transcript is fetched, cleaned, chunked and indexed → ask anything →
> click a timestamp to jump straight to that moment.

## Features

- **Second-accurate citations** — answers carry clickable `[M:SS]` links that seek the player to that exact point.
- **Hybrid retrieval + reranking** — BM25 (lexical) + sentence-embeddings (semantic) fused with Reciprocal Rank Fusion, then a cross-encoder re-ranks the top candidates.
- **A real multi-tool agent** — not a fixed pipeline. The agent chooses between five tools: semantic search, exhaustive exact-match, time-window lookup, whole-video outline, and web search for outside facts.
- **Corrective RAG / self-reflection** — a critic model checks that every claim is grounded in the retrieved evidence; if not, the agent is sent back to its tools to verify and rewrite.
- **Conversational memory** — follow-up questions keep context, persisted per video.
- **Guardrails** — input validation and prompt-injection checks before the agent runs.
- **Evaluation** — RAGAS metrics (faithfulness, context precision/recall, answer relevancy) plus deterministic custom checks.
- **Web UI** — a clean single-page interface with a YouTube player, light/dark mode, and recent-video history.

## Architecture

```mermaid
flowchart LR
  A[YouTube URL] --> B[Ingest and clean transcript]
  B --> C[Timestamp-aware chunking]
  C --> D[Hybrid retrieval: BM25 + embeddings + RRF]
  D --> E[Cross-encoder rerank]
  E --> F[Agent tools]
  F --> G[Agent loop - ReAct]
  G --> H{Critic: grounded?}
  H -- no --> G
  H -- yes --> I[Resolve @seconds to deep links]
  I --> J[Answer with clickable timestamps]
```

## How it works (design notes)

**Citation integrity.** The LLM never computes times or builds URLs — a mistake there
is invisible and misleading. Tools return opaque `[@329]` markers (raw seconds); the
model only *copies* them, and code resolves each one into a `[5:29](…?t=329s)` deep
link. The model literally cannot get a timestamp wrong.

**Tool selection is real.** Because the five tools are genuinely different (exact vs.
semantic vs. time-range vs. outline vs. web), the agent has to reason about which
capability a question needs — the essence of an agent versus a chatbot.

**Reflection catches hallucination.** The critic has no tools and no memory, so it
judges only "draft vs. evidence." A failed check triggers real re-retrieval, not just
rewording, and a hard iteration cap keeps the loop safe.

## Tech stack

Python · LangChain / LangGraph · Google Gemini · sentence-transformers ·
rank-bm25 · cross-encoder reranker · FastAPI · RAGAS · Docker

## Getting started (local)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then put your Google API key in .env

uvicorn ytchat.api:app --reload
# open http://localhost:8000
```

Get a free Google API key at [aistudio.google.com](https://aistudio.google.com/app/apikey).

## Run with Docker

```bash
# with your key in .env:
docker compose up --build
# open http://localhost:8000
```

## Project structure

```
ytchat/
  config.py       # central configuration
  ingest.py       # fetch + clean the transcript
  chunk.py        # timestamp-aware chunking
  retriever.py    # hybrid retrieval + reranking
  agent.py        # the multi-tool agent + reflection loop
  guards.py       # input guardrails
  evaluate.py     # RAGAS + custom evaluation
  api.py          # FastAPI backend
  static/         # single-page web UI
```

## Evaluation

`python -m ytchat.evaluate` runs RAGAS (faithfulness, context precision/recall,
answer relevancy) with a local HuggingFace embedding model, plus deterministic checks
that required facts and valid timestamps appear in each answer.

## Possible extensions

Streaming the agent's steps to the UI · a routing/supervisor multi-agent setup ·
LangSmith tracing + trajectory-level evaluation · semantic caching for repeated questions.

## Acknowledgements

Transcripts via `youtube-transcript-api`. Built as a learning project.