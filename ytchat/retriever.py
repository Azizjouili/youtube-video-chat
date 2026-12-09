import json
from pathlib import Path

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import sys
from .config import DATA_DIR, EMBEDDING_MODEL
from .chunk import chunk_transcript

RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
CHROMA_DIR = DATA_DIR / "chroma"


def reciprocal_rank_fusion(rankings, k=60):
    """Fuse several ranked ID lists into one. Each list votes 1/(k+rank)."""
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


class VideoRetriever:
    def __init__(self, transcript_path):
        data = json.loads(Path(transcript_path).read_text(encoding="utf-8"))
        self.video_id = data["video_id"]
        self.video_url = data["url"]
        self.segments = data["segments"]
        self.chunks = chunk_transcript(self.segments)

        # ---- dense retrieval: persistent vector DB (Chroma) ----
        self._client = chromadb.PersistentClient(
            path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
        )
        self._embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
        name = f"video_{self.video_id}"
        self.collection = self._client.get_or_create_collection(
            name=name, embedding_function=self._embed_fn, metadata={"hnsw:space": "cosine"}
        )
        # Index ONCE. If it's already there with the right number of chunks, reuse it
        # (no re-embedding). Otherwise (re)build it cleanly.
        if self.collection.count() != len(self.chunks):
            if self.collection.count() > 0:
                self._client.delete_collection(name)
                self.collection = self._client.create_collection(
                    name=name, embedding_function=self._embed_fn,
                    metadata={"hnsw:space": "cosine"},
                )
            print(f"[chroma] indexing {len(self.chunks)} chunks for {self.video_id}…", file=sys.stderr)
            self.collection.add(
                ids=[f"c{c['id']}" for c in self.chunks],
                documents=[c["text"] for c in self.chunks],
                metadatas=[{"start": float(c["start"]), "end": float(c["end"])} for c in self.chunks],
            )
        else:
            print(f"[chroma] loaded cached index for {self.video_id}", file=sys.stderr)

        # ---- lexical retrieval (BM25) — cheap, kept in memory ----
        self._id_order = [f"c{c['id']}" for c in self.chunks]
        self._by_id = {f"c{c['id']}": c for c in self.chunks}
        self.bm25 = BM25Okapi([c["text"].lower().split() for c in self.chunks])

        # ---- reranker ----
        self.reranker = CrossEncoder(RERANKER_MODEL)

    def _dense_rank(self, query, candidates, where=None):
        res = self.collection.query(
            query_texts=[query], n_results=min(candidates, len(self.chunks)), where=where
        )
        return res["ids"][0]  # chunk ids, best first

    def _bm25_rank(self, query, candidates):
        scores = self.bm25.get_scores(query.lower().split())
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self._id_order[i] for i in order[:candidates]]

    def retrieve(self, query, k=4, candidates=12, after_seconds=None):
        # metadata filtering: optionally restrict to chunks after a timestamp
        where = {"start": {"$gte": float(after_seconds)}} if after_seconds is not None else None
        dense = self._dense_rank(query, candidates, where=where)
        lexical = self._bm25_rank(query, candidates)
        fused = reciprocal_rank_fusion([dense, lexical])[:candidates]
        docs = [self._by_id[i] for i in fused if i in self._by_id]
        if not docs:
            return []
        scores = self.reranker.predict([(query, d["text"]) for d in docs])
        reranked = [d for _, d in sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)]
        return reranked[:k]