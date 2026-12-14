"""Step 3 of the evaluation: combine answers + RAGAS scores into tables and a chart.

Writes results/metrics.json, results/evaluation.md and results/chunking_comparison.png.
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
STRATEGIES = ["fixed", "recursive"]
LABEL = {"fixed": "Fixed 1,000 chars, no overlap", "recursive": "Recursive 600 chars, 120 overlap"}
URDU_RE = re.compile(r"[؀-ۿ]")


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")] if path.exists() else []


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 3) if xs else None


def summarise(strategy):
    rows = load(RES / f"answers_{strategy}.jsonl")
    ragas = {r["id"]: r for r in load(RES / f"ragas_{strategy}.jsonl")}
    ans = [r for r in rows if r["type"] == "answerable"]
    oos = [r for r in rows if r["type"] == "out_of_scope"]
    urdu = [r for r in rows if r["type"] == "urdu"]
    answered = [r for r in ans if not r["refused"]]

    def cites_gold(r):
        gold = {(g["doc"], g["page"]) for g in r["gold"]}
        return any((c["doc"], c["page"]) in gold for c in r["cited"])

    def cite_precision(r):
        gold = {(g["doc"], g["page"]) for g in r["gold"]}
        return sum((c["doc"], c["page"]) in gold for c in r["cited"]) / len(r["cited"]) if r["cited"] else 0.0

    scored = [ragas[r["id"]] for r in answered if r["id"] in ragas]
    return {
        "strategy": strategy,
        "llm": rows[0]["llm"] if rows else None,
        "answerable": {
            "n": len(ans), "answered": len(answered), "false_refusals": len(ans) - len(answered),
            "citation_correct_page": round(sum(cites_gold(r) for r in answered) / max(len(answered), 1), 3),
            "citation_precision": round(float(np.mean([cite_precision(r) for r in answered])) if answered else 0, 3),
            "no_citation": sum(not r["cited"] for r in answered),
            "ragas_scored": len(scored),
            "faithfulness": mean([s.get("faithfulness") for s in scored]),
            "answer_relevancy": mean([s.get("answer_relevancy") for s in scored]),
            "semantic_similarity": mean([s.get("semantic_similarity") for s in scored]),
            "context_precision": mean([s.get("id_based_context_precision") for s in scored]),
            "context_recall": mean([s.get("id_based_context_recall") for s in scored]),
            "mean_seconds": mean([r["usage"]["seconds"] for r in ans]),
            "mean_tokens": mean([r["usage"]["input_tokens"] + r["usage"]["output_tokens"] for r in answered]),
        },
        "out_of_scope": {
            "n": len(oos), "refused": sum(r["refused"] for r in oos),
            "refused_by_retrieval": sum(r["refused_by"] == "retrieval" for r in oos),
            "refused_by_llm": sum(r["refused_by"] == "llm" for r in oos),
            "hallucinated": [r["question"] for r in oos if not r["refused"]],
        },
        "urdu": {
            "n": len(urdu), "answered": sum(not r["refused"] for r in urdu),
            "answered_in_urdu": sum((not r["refused"]) and bool(URDU_RE.search(r["answer"])) for r in urdu),
            "citation_correct_page": sum((not r["refused"]) and cites_gold(r) for r in urdu),
            "search_queries": [r["search_query"] for r in urdu],
        },
    }


def pct(x):
    return "–" if x is None else f"{x:.0%}"


def num(x):
    return "–" if x is None else f"{x:.3f}"


def main():
    summary = {s: summarise(s) for s in STRATEGIES}
    retrieval = json.loads((RES / "retrieval.json").read_text()) if (RES / "retrieval.json").exists() else None
    (RES / "metrics.json").write_text(json.dumps({"generation": summary, "retrieval": retrieval}, indent=1, ensure_ascii=False))

    a = {s: summary[s]["answerable"] for s in STRATEGIES}
    o = {s: summary[s]["out_of_scope"] for s in STRATEGIES}
    u = {s: summary[s]["urdu"] for s in STRATEGIES}
    md = ["| Metric | " + " | ".join(LABEL[s] for s in STRATEGIES) + " |", "|---|:-:|:-:|"]
    rows = [
        ("RAGAS faithfulness", [num(a[s]["faithfulness"]) for s in STRATEGIES]),
        ("RAGAS answer relevancy", [num(a[s]["answer_relevancy"]) for s in STRATEGIES]),
        ("RAGAS context precision (page IDs)", [num(a[s]["context_precision"]) for s in STRATEGIES]),
        ("RAGAS context recall (page IDs)", [num(a[s]["context_recall"]) for s in STRATEGIES]),
        ("Semantic similarity to reference answer", [num(a[s]["semantic_similarity"]) for s in STRATEGIES]),
        ("Answered (of 40 answerable)", [f'{a[s]["answered"]}/{a[s]["n"]}' for s in STRATEGIES]),
        ("Citation points to a correct page", [pct(a[s]["citation_correct_page"]) for s in STRATEGIES]),
        ("Share of cited pages that are correct", [pct(a[s]["citation_precision"]) for s in STRATEGIES]),
        ("Out-of-scope questions refused (of 10)", [f'{o[s]["refused"]}/{o[s]["n"]}' for s in STRATEGIES]),
        ("Urdu questions answered in Urdu (of 5)", [f'{u[s]["answered_in_urdu"]}/{u[s]["n"]}' for s in STRATEGIES]),
        ("Mean tokens per answer (prompt + answer)", [f'{a[s]["mean_tokens"]:,.0f}' for s in STRATEGIES]),
    ]
    for name, vals in rows:
        md.append(f"| {name} | " + " | ".join(vals) + " |")
    (RES / "evaluation.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # chart
    keys = [("faithfulness", "Faithfulness"), ("answer_relevancy", "Answer relevancy"),
            ("context_precision", "Context precision"), ("context_recall", "Context recall"),
            ("citation_correct_page", "Correct page cited")]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(keys))
    for i, (s, color) in enumerate(zip(STRATEGIES, ["#9aa5b1", "#2f6fdf"])):
        vals = [a[s][k] or 0 for k, _ in keys]
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, label=LABEL[s], color=color)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in vals], fontsize=8, padding=2)
    ax.set_xticks(x, [k[1] for k in keys])
    ax.set_ylim(0, 1.28)
    ax.set_ylabel("score (higher is better)")
    ax.set_title("Chunking strategies compared on 40 answerable questions")
    ax.legend(loc="upper center", ncol=2, fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RES / "chunking_comparison.png", dpi=150)
    print("saved", RES / "chunking_comparison.png")


if __name__ == "__main__":
    main()
