"""Phase 5: evaluate the video-RAG pipeline — Ragas metrics + custom deterministic checks."""
import sys
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import (Faithfulness, ResponseRelevancy,
                           LLMContextPrecisionWithReference, LLMContextRecall)
from ytchat.retriever import VideoRetriever
from ytchat.config import LLM_MODEL, EMBEDDING_MODEL

# Eval set for THIS video — question + reference answer + facts the answer must contain.
# (Edit these for whatever video you ingested.)
DATASET = [
    {"question": "Which countries or regions do they drive through?",
     "reference": "Europe, North America, China, and the Middle East.",
     "must_contain": ["Europe", "China"]},
    {"question": "What vehicle are they driving?",
     "reference": "A brand-new Lamborghini.",
     "must_contain": ["Lamborghini"]},
    {"question": "What do they win if they finish?",
     "reference": "They get to keep the Lamborghini.",
     "must_contain": ["Lamborghini"]},
]

_gen = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)
def generate(question, contexts):
    ctx = "\n".join(contexts)
    r = _gen.invoke(
        f"Answer the question concisely and directly using ONLY this transcript context. "
        f"No preamble or extra commentary.\n\nContext:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    ).content
    return r if isinstance(r, str) else "".join(b["text"] for b in r if b.get("type") == "text")

def main(transcript_path):
    retriever = VideoRetriever(transcript_path)

    samples, custom = [], []
    for case in DATASET:
        chunks = retriever.retrieve(case["question"], k=4)
        contexts = [c["text"] for c in chunks]
        answer = generate(case["question"], contexts)
        samples.append({"user_input": case["question"], "retrieved_contexts": contexts,
                        "response": answer, "reference": case["reference"]})
        custom.append((case["question"],
                       all(s.lower() in answer.lower() for s in case["must_contain"])))

    print("\n=== Custom checks (did it surface the expected facts?) ===")
    for q, ok in custom:
        print(f"  [{'PASS' if ok else 'FAIL'}] {q}")

    # Ragas with Gemini + LOCAL embeddings (avoids the embedding-API 404).
    eval_llm = LangchainLLMWrapper(ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0))
    eval_emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL))
    result = evaluate(
        dataset=EvaluationDataset.from_list(samples),
        metrics=[Faithfulness(), ResponseRelevancy(),
                 LLMContextPrecisionWithReference(), LLMContextRecall()],
        llm=eval_llm, embeddings=eval_emb,
    )
    print("\n=== Ragas metrics ===")
    print(result)

if __name__ == "__main__":
    import sys
    from pathlib import Path

    default = Path(__file__).resolve().parents[1] / "data" / "transcript_6C-xmYnZ_Rc.json"
    path = sys.argv[1] if len(sys.argv) > 1 else str(default)
    main(path)