import re
import json
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from ddgs import DDGS

from .config import GOOGLE_API_KEY, LLM_MODEL, DATA_DIR
from .retriever import VideoRetriever
from .utils import fmt_ts, deep_link
from .guards import check_input

SYSTEM_PROMPT = """You answer questions about ONE specific YouTube video.

You have these tools — choose the right one for each question:
- search_video: semantic + keyword search of the transcript. Your DEFAULT for most questions about what the video says.
- find_all_mentions: every exact occurrence of a word/phrase. Use for "how many times…", "everywhere they mention…", or when the user wants all timestamps for a term.
- get_transcript_window: the verbatim transcript between two timestamps (seconds). Use for "what was said between 3:00 and 5:00".
- get_video_outline: a timestamped skim of the whole video. Use for overviews, structure, or "what's covered".
- web_search: the public web. Use ONLY for facts that are NOT in the video (to verify a claim or add outside context).

Rules:
- Prefer the video. Use web_search only when the transcript cannot answer. When a fact comes from the web, say so and name the source.
- Every claim about the video MUST carry the [@SECONDS] marker(s) exactly as the tools return them, e.g. [@329]. Copy them verbatim. NEVER invent, convert, or reformat them — do not write times like 5:29 yourself.
- If neither the video nor the web answers the question, say so plainly.
- Be concise and direct."""

CRITIC_PROMPT = """You are a strict fact-checker reviewing a DRAFT answer about a YouTube video.
The draft was written using ONLY the EVIDENCE below (raw tool outputs).

Decide whether EVERY factual claim in the DRAFT is supported by the EVIDENCE.
Ignore timestamp/citation formatting and writing style — judge only factual support.

Return ONLY a JSON object, nothing else:
{{"grounded": true, "issues": []}}
or
{{"grounded": false, "issues": ["each unsupported or contradicted claim, briefly"]}}

EVIDENCE:
{evidence}

DRAFT:
{draft}
"""


def _text(content) -> str:
    """Gemini answers can be a list of blocks; flatten to plain text."""
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return content or ""


def _linkify(text: str, video_url: str) -> str:
    def repl(m):
        nums = re.findall(r"@(\d+)", m.group(0))
        return " ".join(f"[{fmt_ts(int(n))}]({deep_link(video_url, int(n))})" for n in nums)
    return re.sub(r"\[\s*@\d+(?:\s*,\s*@\d+)*\s*\]", repl, text)


def _parse_json(text: str):
    text = text.strip()
    try:
        start, end = text.find("{"), text.rfind("}") + 1
        return json.loads(text[start:end])
    except Exception:
        return None


# ---- the critic (its own LLM, no tools, no memory) ----
_CRITIC = None


def _get_critic():
    global _CRITIC
    if _CRITIC is None:
        _CRITIC = ChatGoogleGenerativeAI(model=LLM_MODEL, google_api_key=GOOGLE_API_KEY, temperature=0)
    return _CRITIC


def _critique(draft: str, evidence: str):
    prompt = CRITIC_PROMPT.format(evidence=evidence[:6000], draft=draft)
    raw = _text(_get_critic().invoke(prompt).content)
    data = _parse_json(raw)
    if not data:
        return True, []  # fail open: never block an answer on a parse error
    return bool(data.get("grounded", True)), (data.get("issues") or [])


def _this_turn(messages):
    """Messages produced during the latest turn (after the last human message)."""
    idx = max(i for i, m in enumerate(messages) if getattr(m, "type", None) == "human")
    return messages[idx:]


def _evidence(messages) -> str:
    return "\n\n".join(str(m.content) for m in _this_turn(messages) if getattr(m, "type", None) == "tool")


def answer(agent, question, config, video_url, max_revisions=1, verbose=False) -> str:
    """Run one turn with a reflection loop: draft -> critic -> (revise)."""
    result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
    messages = result["messages"]
    draft = _text(messages[-1].content)
    evidence = _evidence(messages)

    revisions = 0
    # Only reflect when the answer actually used tools (nothing to ground small-talk against).
    while evidence.strip() and revisions < max_revisions:
        grounded, issues = _critique(draft, evidence)
        if verbose:
            print(f"  [critic] grounded={grounded}" + (f"  issues={issues}" if issues else ""))
        if grounded:
            break
        revisions += 1
        if verbose:
            print("  [critic] revising…")
        instruction = (
            "Revise your previous answer. These claims were NOT supported by the tool results: "
            + "; ".join(issues)
            + ". Use your tools again to verify or correct them, then rewrite the answer. "
            "State only what the tools support, and keep the [@SECONDS] markers exactly."
        )
        result = agent.invoke({"messages": [{"role": "user", "content": instruction}]}, config)
        messages = result["messages"]
        draft = _text(messages[-1].content)
        evidence = _evidence(messages) or evidence

    return _linkify(draft, video_url)


def build_video_agent(transcript_path, checkpointer=None):
    retriever = VideoRetriever(transcript_path)
    data = json.loads(Path(transcript_path).read_text(encoding="utf-8"))
    segments = data["segments"]

    @tool
    def search_video(query: str) -> str:
        """Semantic + keyword search of the video transcript. Use for most questions
        about what the video discusses. Returns passages tagged with [@seconds] markers."""
        hits = retriever.retrieve(query, k=4)
        if not hits:
            return "No relevant passages found."
        return "\n\n".join(f"[@{int(c['start'])}] {c['text']}" for c in hits)

    @tool
    def find_all_mentions(term: str) -> str:
        """Find EVERY place a word or phrase is spoken (exact, case-insensitive).
        Use for 'how many times' or 'everywhere they say X' questions."""
        tl = term.lower()
        hits = [s for s in segments if tl in s["text"].lower()]
        if not hits:
            return f'"{term}" is never mentioned in the video.'
        lines = [f"[@{int(s['start'])}] {s['text']}" for s in hits[:30]]
        more = "" if len(hits) <= 30 else f"\n…and {len(hits) - 30} more."
        return f'Found {len(hits)} mention(s) of "{term}":\n' + "\n".join(lines) + more

    @tool
    def get_transcript_window(start_seconds: int, end_seconds: int) -> str:
        """Return the verbatim transcript spoken between two timestamps (in seconds),
        with a [@seconds] marker roughly every 15s so each point can be cited accurately.
        Use when the user asks what was said during a specific time range."""
        seg = [s for s in segments if start_seconds <= s["start"] <= end_seconds]
        if not seg:
            return "No transcript found in that time range."
        out, last = [], -999
        for s in seg:
            if s["start"] - last >= 15:
                out.append(f"[@{int(s['start'])}]")
                last = s["start"]
            out.append(s["text"])
        return " ".join(out)

    @tool
    def get_video_outline() -> str:
        """Return a timestamped skim of the whole video (markers spread across its length).
        Use for overviews, structure, chapters, or 'what is covered'."""
        if not segments:
            return "No transcript available."
        step = max(1, len(segments) // 12)
        lines = []
        for s in segments[::step]:
            preview = " ".join(s["text"].split()[:14])
            lines.append(f"[@{int(s['start'])}] {preview}…")
        return "Video outline:\n" + "\n".join(lines)

    @tool
    def web_search(query: str) -> str:
        """Search the public web for facts NOT in the video (to verify a claim or add
        outside context). Use only when the transcript cannot answer. Names its sources."""
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=4))
        except Exception as e:
            return f"Web search is unavailable right now ({e}). Answer from the video only."
        if not results:
            return "No web results found."
        return "\n\n".join(f"{r['title']}: {r['body']} ({r['href']})" for r in results)

    tools = [search_video, find_all_mentions, get_transcript_window, get_video_outline, web_search]

    model = ChatGoogleGenerativeAI(
        model=LLM_MODEL, google_api_key=GOOGLE_API_KEY, temperature=0
    )
    agent = create_agent(model, tools, system_prompt=SYSTEM_PROMPT, checkpointer=checkpointer)
    return agent, retriever


if __name__ == "__main__":
    path = DATA_DIR / "transcript_6C-xmYnZ_Rc.json"
    with SqliteSaver.from_conn_string(str(DATA_DIR / "chat_memory.db")) as saver:
        agent, retriever = build_video_agent(path, checkpointer=saver)
        config = {"configurable": {"thread_id": retriever.video_id}}
        print("Ask about the video (type 'quit' to exit).")
        while True:
            q = input("\nYou: ").strip()
            if q in {"quit", "exit"}:
                break
            err = check_input(q)
            if err:
                print("Guard:", err)
                continue
            final = answer(agent, q, config, retriever.video_url, verbose=True)
            print("\nAssistant:", final)