from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from shared.embeddings import get_embedder, cosine
import numpy as np

FIXED_QUESTIONS = [
    ("What is the refund policy?", "refund policy"),
    ("Which page mentions deployment?", "deployment"),
    ("What are the action items?", "action items"),
]


def score_overlap(answer: str, expected: str) -> float:
    emb = get_embedder().encode([answer, expected])
    return cosine(np.asarray(emb[0]), np.asarray(emb[1]))


if __name__ == "__main__":
    for answer, expected in FIXED_QUESTIONS:
        print({"answer": answer, "expected": expected, "score": round(score_overlap(answer, expected), 3)})
