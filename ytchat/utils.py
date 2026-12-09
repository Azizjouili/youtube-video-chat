"""Small shared helpers."""
def fmt_ts(seconds: float) -> str:
    s = int(seconds); h, rem = divmod(s, 3600); m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"

def deep_link(video_url: str, seconds: float) -> str:
    """A YouTube link that jumps to a specific second: https://youtu.be/ID?t=123s"""
    return f"{video_url}?t={int(seconds)}s"