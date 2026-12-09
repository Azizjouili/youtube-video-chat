"""Phase 6: FastAPI backend + web chat UI with clickable timestamp citations."""
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from langgraph.checkpoint.memory import InMemorySaver
from ytchat.ingest import ingest
from ytchat.agent import build_video_agent, _linkify, answer
from ytchat.guards import check_input
from ytchat.config import DATA_DIR
import json, urllib.request, urllib.parse

app = FastAPI(title="YouTube Video Chat")
STATIC = Path(__file__).parent / "static"

_saver = InMemorySaver()            # conversation memory, shared; thread_id = video id
_sessions: dict[str, dict] = {}     # video_id -> {"agent", "retriever"}

class IngestReq(BaseModel):
    url: str
class ChatReq(BaseModel):
    video_id: str
    question: str

def fetch_meta(vid: str) -> dict:
    """Get the video title/author/thumbnail from YouTube's free oEmbed endpoint."""
    thumb = f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"
    try:
        q = urllib.parse.urlencode({"url": f"https://youtu.be/{vid}", "format": "json"})
        with urllib.request.urlopen(f"https://www.youtube.com/oembed?{q}", timeout=10) as r:
            d = json.loads(r.read())
        return {"title": d.get("title", vid), "author": d.get("author_name", ""),
                "thumbnail": d.get("thumbnail_url", thumb)}
    except Exception:
        return {"title": vid, "author": "", "thumbnail": thumb}


@app.post("/ingest")
def ingest_endpoint(req: IngestReq):
    try:
        data = ingest(req.url)
    except Exception as e:
        return {"error": str(e)}
    vid = data["video_id"]
    if vid not in _sessions:                           # build once, reuse on re-load
        path = DATA_DIR / f"transcript_{vid}.json"
        agent, retriever = build_video_agent(str(path), checkpointer=_saver)
        _sessions[vid] = {"agent": agent, "retriever": retriever, "meta": fetch_meta(vid)}
    return {"video_id": vid, "url": data["url"],
            "segments": len(data["segments"]), **_sessions[vid]["meta"]}

@app.post("/chat")
def chat(req: ChatReq):
    err = check_input(req.question)
    if err:
        return {"answer": err}
    sess = _sessions.get(req.video_id)
    if not sess:
        return {"answer": "Please load the video first."}
    agent, retriever = sess["agent"], sess["retriever"]
    config = {"configurable": {"thread_id": req.video_id}}
    return {"answer": answer(agent, req.question, config, retriever.video_url)}

@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")