"""Step 1 of the evaluation: answer every question in eval/qa.jsonl with each chunking strategy.

Saves one JSON line per question to results/answers_<strategy>.jsonl (resumable: questions
already answered are skipped), with the answer, cited pages and retrieved passages.

Example (local model through Ollama, no API key):
    LLM_PROVIDER=ollama LLM_MODEL=qwen3:4b-instruct python eval/run_eval.py
Example (Gemini):
    LLM_PROVIDER=gemini GOOGLE_API_KEY=... python eval/run_eval.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from documind.config import settings  # noqa: E402
from documind.library import build_sample_index  # noqa: E402
from documind.llm import get_chat_model  # noqa: E402
from documind.rag import answer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=["fixed", "recursive"])
    ap.add_argument("--qa", default=str(ROOT / "eval" / "qa.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    questions = [json.loads(line) for line in open(args.qa, encoding="utf-8")]
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    llm = get_chat_model()
    print(f"LLM: {settings.provider} / {settings.model}; {len(questions)} questions")

    for strategy in args.strategies:
        index = build_sample_index(strategy)
        path = out_dir / f"answers_{strategy}.jsonl"
        done = {json.loads(line)["id"] for line in open(path, encoding="utf-8")} if path.exists() else set()
        print(f"\n== {strategy}: {len(index.chunks)} chunks, {len(done)} already answered")
        for q in questions:
            if q["id"] in done:
                continue
            t = time.time()
            for attempt in range(3):  # retry if the server returned an empty answer
                r = answer(index, q["question"], llm=llm)
                if r["answer"].strip():
                    break
            if not r["answer"].strip():
                print(f"{q['id']}: empty answer after 3 attempts, skipped")
                continue
            row = {**q, "strategy": strategy, "answer": r["answer"], "refused": r["refused"],
                   "refused_by": r["refused_by"], "search_query": r["search_query"],
                   "cited": [{"doc": s["doc_id"], "page": s["page"]} for s in r["sources"]],
                   "contexts": [c["text"] for c in r["retrieved"]],
                   "context_ids": [f'{c["doc_id"]}:p{c["page"]}' for c in r["retrieved"]],
                   "top_score": r["retrieved"][0]["score"] if r["retrieved"] else None,
                   "usage": r["usage"], "llm": f"{settings.provider}/{settings.model}"}
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{q['id']} [{q['type'][:4]}] {time.time() - t:5.1f}s refused={r['refused']!s:5} "
                  f"cited={[(c['doc'], c['page']) for c in row['cited']]} | {r['answer'][:70]!r}", flush=True)


if __name__ == "__main__":
    main()
