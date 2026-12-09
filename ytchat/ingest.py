"""Phase 1: fetch a YouTube video's timestamped transcript into data/, cleaned."""
import json, re, sys
from youtube_transcript_api import YouTubeTranscriptApi
from ytchat.config import DATA_DIR

def video_id_from_url(url: str) -> str:
    m = re.search(r"(?:v=|/shorts/|youtu\.be/|/embed/)([A-Za-z0-9_-]{11})", url)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url):
        return url
    raise ValueError(f"Couldn't find a video id in: {url}")

def _pick_original(transcript_list):
    """Choose the ORIGINAL-language track: prefer the auto-generated one (speech
    recognition of the actual audio), falling back to any manually-created track.
    This avoids translated caption tracks (e.g. English subs on a French video)."""
    generated, manual = [], []
    for t in transcript_list:
        (generated if t.is_generated else manual).append(t)
    if generated:
        return generated[0]      # ASR in the spoken language = the original
    if manual:
        return manual[0]
    raise RuntimeError("No transcript available for this video.")

def get_transcript(video_id):
    """Fetch the transcript in the video's original language.
    Supports both the modern (v1.0+) instance API and the legacy classmethod API."""
    if hasattr(YouTubeTranscriptApi, "get_transcript"):
        tlist = YouTubeTranscriptApi.list_transcripts(video_id)   # legacy API
        return _pick_original(tlist).fetch()
    else:
        tlist = YouTubeTranscriptApi().list(video_id)             # modern API
        return _pick_original(tlist).fetch().to_raw_data()

def _normalize(text: str) -> str:
    """Flatten ALL whitespace: non-breaking spaces, zero-width spaces, newlines, runs of spaces."""
    text = text.replace("\xa0", " ").replace("\u200b", "")   # nbsp, zero-width space
    return re.sub(r"\s+", " ", text).strip()                 # any whitespace run -> one space

def clean_segments(segments: list[dict]) -> list[dict]:
    """Fix the two auto-caption problems: messy whitespace, and duplicate rolling lines."""
    cleaned, seen = [], set()
    for seg in segments:
        text = _normalize(seg["text"])
        if not text:
            continue
        key = (round(seg["start"], 1), text)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({"text": text, "start": float(seg["start"]),
                        "duration": float(seg.get("duration", 0.0))})
    return cleaned

def fmt_ts(seconds: float) -> str:
    s = int(seconds); h, rem = divmod(s, 3600); m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"

def ingest(url: str) -> dict:
    vid = video_id_from_url(url)
    out = DATA_DIR / f"transcript_{vid}.json"
    if out.exists():                                   # reuse cached transcript — no re-fetch
        return json.loads(out.read_text(encoding="utf-8"))
    raw = get_transcript(vid)
    segments = clean_segments(raw)
    data = {"video_id": vid, "url": f"https://youtu.be/{vid}", "segments": segments}
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data

if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else input("YouTube URL: ")
    ingest(url)