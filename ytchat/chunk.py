"""Phase 2a: group tiny transcript segments into timestamped chunks."""

def chunk_transcript(segments: list[dict], target_chars: int = 600,
                     overlap_segments: int = 2) -> list[dict]:
    """Merge consecutive segments into ~target_chars chunks, each keeping start/end times.

    overlap_segments repeats a couple of segments between neighbours, so a sentence split
    across a chunk boundary still appears whole in one chunk.
    """
    chunks, i, n = [], 0, len(segments)
    while i < n:
        buf, chars, j = [], 0, i
        while j < n and chars < target_chars:
            buf.append(segments[j])
            chars += len(segments[j]["text"]) + 1
            j += 1
        chunks.append({
            "id": len(chunks),
            "text": " ".join(s["text"] for s in buf),
            "start": buf[0]["start"],                        # ← the moment this chunk begins
            "end": buf[-1]["start"] + buf[-1]["duration"],
        })
        if j >= n:
            break
        i = max(i + 1, j - overlap_segments)                 # advance, with overlap, always progress
    return chunks