# 🎬 YouTube Video Chat

Chat with any YouTube video and get answers **cited to the exact second** — every
claim links to the moment in the video where it was said. Built as a hands-on study
of modern agentic RAG: a multi-tool agent that chooses how to search, verifies its
own answers, and never does timestamp math it could get wrong.

> Paste a URL → the transcript is fetched, cleaned, chunked and indexed in a vector DB →
> ask anything → click a timestamp to jump straight to that moment.

## Features

- **Second-accurate citations** — answers carry clickable `[M:SS]` links that seek the player to that exact point.
- **Persistent vector database (Chroma)** — embeddings are stored once and reused, with per-video collections and timestamp metadata.
- **Hybrid retrieval + reranking** — BM25 (lexical) + sentence-embeddings (semantic) fused with Reciprocal Rank Fusion, then a cross-encoder re-ranks the top candidates.
- **A real multi-tool agent** — not a fixed pipeline. The agent chooses between five tools: semantic search, exhaustive exact-match, time-window lookup, whole-video outline, and web search for outside facts.
- **Corrective RAG / self-reflection** — a critic model checks that every claim is grounded in the retrieved evidence; if not, the agent is sent back to its tools to verify and rewrite.
- **MCP server** — the same tools are exposed over the Model Context Protocol, so any MCP client (Claude Desktop, IDEs, other agents) can use them.
- **Conversational memory** — follow-up questions keep context, persisted per video.
- **Guardrails** — input validation and prompt-injection checks before the agent runs.
- **Evaluation** — RAGAS metrics (faithfulness, context precision/recall, answer relevancy) plus deterministic custom checks.
- **Web UI** — a clean single-page interface with a YouTube player, light/dark mode, and recent-video history.

## Architecture

```mermaid
flowchart LR
  A[YouTube URL] --> B[Ingest and clean transcript]
  B --> C[Timestamp-aware chunking]
  C --> D[Chroma vector DB - persistent]
  D --> E[Hybrid retrieval: BM25 + embeddings + RRF]
  E --> F[Cross-encoder rerank]
  F --> G[Agent tools]
  G --> H[Agent loop - ReAct]
  H --> I{Critic: grounded?}
  I -- no --> H
  I -- yes --> J[Resolve @seconds to deep links]
  J --> K[Answer with clickable timestamps]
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

**Vector DB, embedded once.** Chunks are embedded into a persistent Chroma collection
the first time a video is seen and reused on every later run, with `start`/`end`
timestamps stored as metadata for optional time-range filtering.

## Tech stack

Python · LangChain / LangGraph · Google Gemini · Chroma (vector DB) ·
sentence-transformers · rank-bm25 · cross-encoder reranker · FastAPI ·
FastMCP (Model Context Protocol) · RAGAS · Docker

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

## Use as an MCP server

The video tools are also exposed as a [Model Context Protocol](https://modelcontextprotocol.io)
server, so any MCP client (Claude Desktop, IDEs, other agents) can use them —
`search_video`, `find_all_mentions`, `get_transcript_window`, `get_video_outline`,
`web_search`, and `get_video_info`.

Inspect the tools locally:

```bash
npx @modelcontextprotocol/inspector python -m ytchat.mcp_server
```

Wire it into Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "youtube-video-chat": {
      "command": "/path/to/.venv/bin/python",
      "args": ["-m", "ytchat.mcp_server"],
      "cwd": "/path/to/project"
    }
  }
}
```

## Project structure

```
ytchat/
  config.py       # central configuration
  ingest.py       # fetch + clean the transcript
  chunk.py        # timestamp-aware chunking
  retriever.py    # Chroma vector DB + hybrid retrieval + reranking
  agent.py        # the multi-tool agent + reflection loop
  guards.py       # input guardrails
  evaluate.py     # RAGAS + custom evaluation
  api.py          # FastAPI backend
  mcp_server.py   # exposes the tools over the Model Context Protocol
  static/         # single-page web UI
```

## Evaluation

`python -m ytchat.evaluate` runs RAGAS (faithfulness, context precision/recall,
answer relevancy) with a local HuggingFace embedding model, plus deterministic checks
that required facts and valid timestamps appear in each answer.

## Possible extensions

Streaming the agent's steps to the UI · a routing/supervisor multi-agent setup ·
LangSmith / Langfuse tracing + trajectory-level evaluation · long-term agentic
memory across sessions · semantic caching for repeated questions.

## Acknowledgements

Transcripts via `youtube-transcript-api`. Built as a learning project.