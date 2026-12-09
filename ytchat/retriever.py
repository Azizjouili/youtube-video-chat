"""Phase 2b: hybrid retrieval (BM25 + embeddings, RRF-fused, then cross-encoder rerank)."""
import json
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from ytchat.chunk import chunk_transcript
from ytchat.config import EMBEDDING_MODEL
from ytchat.utils import fmt_ts, deep_link

def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Fuse several ranked lists of chunk ids by rank alone — no score normalization needed."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return fused

class VideoRetriever:
    def __init__(self, transcript_path: str | Path):
        data = json.loads(Path(transcript_path).read_text(encoding="utf-8"))
        self.video_url = data["url"]
        self.chunks = chunk_transcript(data["segments"])            # timestamped chunks
        texts = [c["text"] for c in self.chunks]
        self.video_id = data["video_id"]

        # Dense: embeddings for semantic similarity.
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.embeddings = self.embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        # Sparse: BM25 for exact keywords (names, numbers).
        self.bm25 = BM25Okapi([t.lower().split() for t in texts])
        # Reranker: scores (query, chunk) pairs precisely, run only on the top candidates.
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def retrieve(self, query: str, k: int = 4, candidates: int = 12) -> list[dict]:
        # 1. Two rankings: dense (cosine via dot product) and sparse (BM25).
        q_emb = self.embedder.encode(query, normalize_embeddings=True, convert_to_numpy=True)
        dense_rank = list(np.argsort(-(self.embeddings @ q_emb)))
        bm25_rank = list(np.argsort(-self.bm25.get_scores(query.lower().split())))

        # 2. Fuse them, take the top candidates.
        fused = reciprocal_rank_fusion([dense_rank, bm25_rank])
        top = [i for i, _ in sorted(fused.items(), key=lambda x: -x[1])[:candidates]]

        # 3. Rerank the candidates, keep the best k.
        scores = self.reranker.predict([(query, self.chunks[i]["text"]) for i in top])
        best = [top[idx] for idx in np.argsort(-scores)[:k]]
        return [self.chunks[i] for i in best]

if __name__ == "__main__":
    import sys
    path, query = sys.argv[1], sys.argv[2]
    r = VideoRetriever(path)
    print(f"{len(r.chunks)} chunks built.\n\nQuery: {query}\n")
    for c in r.retrieve(query):
        print(f"[{fmt_ts(c['start'])}–{fmt_ts(c['end'])}]  {deep_link(r.video_url, c['start'])}")
        print(f"  {c['text'][:220]}\n")