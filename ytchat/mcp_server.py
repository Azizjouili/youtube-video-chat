import sys
import json
import urllib.parse
import urllib.request

from fastmcp import FastMCP
from ddgs import DDGS

from .config import DATA_DIR
from .ingest import ingest
from .retriever import VideoRetriever
from .utils import fmt_ts, deep_link

mcp = FastMCP("youtube-video-chat")

_retrievers = {}


def _get(url: str):
    """Ingest (cached) and return a retriever for the video, plus its canonical URL."""
    data = ingest(url)
    vid = data["video_id"]
    if vid not in _retrievers:
        _retrievers[vid] = VideoRetriever(DATA_DIR / f"transcript_{vid}.json")
    return _retrievers[vid], data["url"]


def _link(url: str, seconds) -> str:
    return f"[{fmt_ts(seconds)}]({deep_link(url, seconds)})"


@mcp.tool()
def search_video(url: str, query: str) -> str:
    """Search a YouTube video's transcript (semantic + keyword) for content related to the query.
    Returns the most relevant passages, each prefixed with a clickable timestamp deep-link."""
    r, vurl = _get(url)
    hits = r.retrieve(query, k=4)
    if not hits:
        return "No relevant passages found."
    return "\n\n".join(f"{_link(vurl, c['start'])} {c['text']}" for c in hits)


@mcp.tool()
def find_all_mentions(url: str, term: str) -> str:
    """Find EVERY place a word or phrase is spoken in a YouTube video (exact, case-insensitive).
    Returns each occurrence with a clickable timestamp."""
    r, vurl = _get(url)
    tl = term.lower()
    hits = [s for s in r.segments if tl in s["text"].lower()]
    if not hits:
        return f'"{term}" is never mentioned in the video.'
    lines = [f"{_link(vurl, s['start'])} {s['text']}" for s in hits[:30]]
    more = "" if len(hits) <= 30 else f"\n…and {len(hits) - 30} more."
    return f'Found {len(hits)} mention(s) of "{term}":\n' + "\n".join(lines) + more


@mcp.tool()
def get_transcript_window(url: str, start_seconds: int, end_seconds: int) -> str:
    """Return the verbatim transcript spoken between two timestamps (in seconds) of a YouTube video,
    with a clickable timestamp roughly every 15 seconds."""
    r, vurl = _get(url)
    seg = [s for s in r.segments if start_seconds <= s["start"] <= end_seconds]
    if not seg:
        return "No transcript found in that time range."
    out, last = [], -999
    for s in seg:
        if s["start"] - last >= 15:
            out.append(_link(vurl, s["start"]))
            last = s["start"]
        out.append(s["text"])
    return " ".join(out)


@mcp.tool()
def get_video_outline(url: str) -> str:
    """Return a timestamped skim of a whole YouTube video (clickable markers across its length)."""
    r, vurl = _get(url)
    segs = r.segments
    if not segs:
        return "No transcript available."
    step = max(1, len(segs) // 12)
    lines = [f"{_link(vurl, s['start'])} " + " ".join(s["text"].split()[:14]) + "…" for s in segs[::step]]
    return "Video outline:\n" + "\n".join(lines)


@mcp.tool()
def web_search(query: str) -> str:
    """Search the public web for facts not contained in a video. Returns snippets with source links."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=4))
    except Exception as e:
        return f"Web search is unavailable right now ({e})."
    if not results:
        return "No web results found."
    return "\n\n".join(f"{x['title']}: {x['body']} ({x['href']})" for x in results)


@mcp.tool()
def get_video_info(url: str) -> str:
    """Return basic info (title, channel) for a YouTube video."""
    try:
        api = "https://www.youtube.com/oembed?" + urllib.parse.urlencode({"url": url, "format": "json"})
        with urllib.request.urlopen(api, timeout=10) as resp:
            meta = json.load(resp)
        return f"Title: {meta.get('title')}\nChannel: {meta.get('author_name')}"
    except Exception as e:
        return f"Could not fetch video info ({e})."


if __name__ == "__main__":
    mcp.run()  # stdio transport