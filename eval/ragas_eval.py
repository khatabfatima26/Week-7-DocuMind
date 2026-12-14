"""Step 2 of the evaluation: score the saved answers with RAGAS.

Metrics (per answered question):
  faithfulness         - share of the answer's claims supported by the retrieved passages (LLM judge)
  answer_relevancy     - does the answer address the question? (LLM writes a question back, compared by embeddings)
  semantic_similarity  - embedding similarity between the answer and the reference answer (no LLM)
  context_precision    - ID-based: share of retrieved passages that come from a gold page (no LLM)
  context_recall       - ID-based: share of gold pages found among the retrieved passages (no LLM)

Each sample is scored separately and appended to results/ragas_<strategy>.jsonl, so the run can be resumed.
The judge LLM is chosen with the same LLM_PROVIDER / LLM_MODEL settings as the app.
"""
import argparse
import json
import math
import re
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from langchain_core.embeddings import Embeddings  # noqa: E402
from ragas import EvaluationDataset, evaluate  # noqa: E402
from ragas.embeddings import LangchainEmbeddingsWrapper  # noqa: E402
from ragas.llms import LangchainLLMWrapper  # noqa: E402
from ragas.metrics import (Faithfulness, IDBasedContextPrecision, IDBasedContextRecall,  # noqa: E402
                           ResponseRelevancy, SemanticSimilarity)
from ragas.run_config import RunConfig  # noqa: E402

from documind.config import settings  # noqa: E402
from documind.index import embed_passages, embed_query  # noqa: E402
from documind.llm import get_chat_model  # noqa: E402


class LocalEmbeddings(Embeddings):
    """The app's own embedding model (bge-small, runs locally) in LangChain's interface."""

    def embed_documents(self, texts):
        return embed_passages(texts).tolist()

    def embed_query(self, text):
        return embed_query(text).tolist()


def strip_citations(text: str) -> str:
    return re.sub(r"\s*\[\d+(?:\s*[,;]\s*\d+)*\]", "", text).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=["fixed", "recursive"])
    ap.add_argument("--types", nargs="+", default=["answerable"])
    args = ap.parse_args()

    embeddings = LangchainEmbeddingsWrapper(LocalEmbeddings())
    run_config = RunConfig(timeout=1200, max_workers=1, max_retries=2)
    print(f"Judge: {settings.provider}/{settings.model}")

    # Alternate between strategies question by question, so partial results stay a paired comparison.
    todo = []
    for strategy in args.strategies:
        rows = [json.loads(line) for line in open(ROOT / "results" / f"answers_{strategy}.jsonl", encoding="utf-8")]
        out = ROOT / "results" / f"ragas_{strategy}.jsonl"
        done = {json.loads(line)["id"] for line in open(out, encoding="utf-8")} if out.exists() else set()
        todo += [(r["id"], strategy, r) for r in rows if r["type"] in args.types and not r["refused"] and r["id"] not in done]
    # questions in a fixed random order (seed 7), so a partial run is a random sample of questions
    import random
    ids = sorted({q for q, _, _ in todo})
    random.Random(7).shuffle(ids)
    position = {q: i for i, q in enumerate(ids)}
    todo.sort(key=lambda x: (position[x[0]], x[1]))
    print(f"{len(todo)} answers to score")
    if True:
        for _, strategy, r in todo:
            out = ROOT / "results" / f"ragas_{strategy}.jsonl"
            t = time.time()
            sample = {
                "user_input": r["question"],
                "response": strip_citations(r["answer"]),
                "retrieved_contexts": r["contexts"],
                "reference": r["reference"],
                "retrieved_context_ids": r["context_ids"],
                "reference_context_ids": [f'{g["doc"]}:p{g["page"]}' for g in r["gold"]],
            }
            # a fresh judge client per sample: each evaluate() call runs in a new event loop
            judge = LangchainLLMWrapper(get_chat_model(temperature=0.0, max_tokens=1500))
            faithfulness = Faithfulness()
            # Shorter verdict reasons: same verdicts, ~25% faster with a small local judge.
            faithfulness.nli_statements_prompt.instruction += " Keep each reason to one short sentence."
            metrics = [faithfulness, ResponseRelevancy(strictness=1), SemanticSimilarity(),
                       IDBasedContextPrecision(), IDBasedContextRecall()]
            result = evaluate(EvaluationDataset.from_list([sample]), metrics=metrics, llm=judge,
                              embeddings=embeddings, run_config=run_config, show_progress=False)
            scores = {k: (None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 4))
                      for k, v in result.to_pandas().iloc[0].items()
                      if k in ("faithfulness", "answer_relevancy", "semantic_similarity",
                               "id_based_context_precision", "id_based_context_recall")}
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": r["id"], "strategy": strategy, **scores,
                                    "judge": f"{settings.provider}/{settings.model}"}) + "\n")
            print(f"{r['id']} {strategy:9s} {time.time() - t:5.1f}s {scores}", flush=True)


if __name__ == "__main__":
    main()
