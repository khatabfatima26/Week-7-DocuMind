"""Retrieval-only evaluation (no LLM needed): is the gold page among the retrieved passages?

Compares both chunking strategies x four search modes (vector, BM25, hybrid, hybrid + re-ranking)
on the answerable questions, and records the re-ranker score of the best passage for
answerable vs out-of-scope questions (used to set MIN_RELEVANCE).
Writes results/retrieval.json and results/retrieval.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from documind.config import settings  # noqa: E402
from documind.library import build_sample_index  # noqa: E402

MODES = [("vector", False, "Vector only"), ("bm25", False, "BM25 only"),
         ("hybrid", False, "Hybrid (RRF)"), ("hybrid", True, "Hybrid + re-ranking")]


def main():
    qa = [json.loads(line) for line in open(ROOT / "eval" / "qa.jsonl", encoding="utf-8")]
    answerable = [q for q in qa if q["type"] == "answerable"]
    out_of_scope = [q for q in qa if q["type"] == "out_of_scope"]
    k = settings.top_k
    results = {"k": k, "n_questions": len(answerable), "strategies": {}}
    lines = [f"| Chunking | Search | Hit@1 | Hit@{k} | MRR@{k} |", "|---|---|:-:|:-:|:-:|"]
    for strategy in ["fixed", "recursive"]:
        index = build_sample_index(strategy)
        lens = [len(c.text) for c in index.chunks]
        entry = {"chunks": len(index.chunks), "mean_chars": round(float(np.mean(lens)), 1),
                 "median_chars": float(np.median(lens)), "modes": {}}
        for mode, rerank, label in MODES:
            hit1 = hitk = mrr = 0.0
            for q in answerable:
                gold = {(g["doc"], g["page"]) for g in q["gold"]}
                hits = index.search(q["question"], k=k, mode=mode, rerank=rerank)
                ranks = [i for i, h in enumerate(hits, 1) if (h.chunk.doc_id, h.chunk.page) in gold]
                hit1 += bool(ranks and ranks[0] == 1)
                hitk += bool(ranks)
                mrr += 1 / ranks[0] if ranks else 0
            n = len(answerable)
            entry["modes"][label] = {"hit@1": round(hit1 / n, 3), f"hit@{k}": round(hitk / n, 3), "mrr": round(mrr / n, 3)}
            lines.append(f"| {strategy} | {label} | {hit1 / n:.0%} | {hitk / n:.0%} | {mrr / n:.3f} |")
        entry["top_rerank_answerable"] = [round(index.search(q["question"], k=1)[0].rerank, 3) for q in answerable]
        entry["top_rerank_out_of_scope"] = [round(index.search(q["question"], k=1)[0].rerank, 3) for q in out_of_scope]
        results["strategies"][strategy] = entry
        print(strategy, entry["modes"])
    (ROOT / "results" / "retrieval.json").write_text(json.dumps(results, indent=1))
    (ROOT / "results" / "retrieval.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
