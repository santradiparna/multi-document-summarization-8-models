"""Score every model on the same test examples and compare CoheraText with each of the others.

  python evaluate.py score --dataset newssumm --limit 200   writes results/per_example/<dataset>/<model>.csv
  python evaluate.py table                                  writes results/*.csv from the per-example files
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import data as D  # noqa: E402

CONTROL = "T5 fine-tuned (control)"
MODELS = ["CoheraText", "SAGE-MDS RL", "BART", "LED", "T5", "PEGASUS", "PRIMERA", "BigBird-Pegasus", CONTROL]
RESULTS = D.REPO / "results"
METRICS = ["rouge1_f1", "rouge2_f1", "rougeL_f1", "bertscore_f1", "coverage", "copy_rate", "repetition", "words", "reward"]


def score(dataset: str, limit: int, models: list[str]) -> None:
    from core import metrics
    examples = D.sample(dataset, limit)
    for m in models:
        source = "T5" if m == "SAGE-MDS RL" and dataset != "newssumm" else m  # one article: nothing to select
        preds = {r["id"]: r["prediction"] for r in D.read_jsonl(D.prediction_path(dataset, source))}
        missing = sum(e["id"] not in preds for e in examples)
        if missing:
            print(f"{dataset}/{m}: skipped, {missing} of {len(examples)} predictions missing")
            continue
        frame = metrics.score(dataset, examples, [preds[e["id"]] for e in examples])
        path = RESULTS / "per_example" / dataset / f"{D.slug(m)}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.round(6).to_csv(path, index=False)
        print(f"{dataset}/{m}: {len(frame)} scored, ROUGE-L {frame['rougeL_f1'].mean():.4f}, reward {frame['reward'].mean():.4f}", flush=True)


def interval(x: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(D.SEED)
    means = x[rng.integers(0, len(x), (5000, len(x)))].mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def table() -> None:
    rows, pairs = [], []
    for d in D.DATASETS:
        frames = {m: pd.read_csv(p, dtype={"id": str}).set_index("id") for m in MODELS
                  if (p := RESULTS / "per_example" / d / f"{D.slug(m)}.csv").exists()}
        if "CoheraText" not in frames:
            continue
        ours = frames["CoheraText"]
        for m, f in frames.items():
            if set(f.index) != set(ours.index):
                raise RuntimeError(f"{d}/{m} was scored on different examples")
            f = f.loc[ours.index]
            lo, hi = interval(f["rougeL_f1"].to_numpy())
            rows.append({"dataset": D.LABEL[d], "model": m, "examples": len(f), **{k: f[k].mean() for k in METRICS},
                         "rougeL_low": lo, "rougeL_high": hi})
            if m != "CoheraText":
                for k in ("rouge1_f1", "rouge2_f1", "rougeL_f1", "bertscore_f1", "reward"):
                    diff = (ours[k] - f[k]).to_numpy()
                    lo, hi = interval(diff)
                    pairs.append({"dataset": D.LABEL[d], "compared_with": m, "metric": k, "difference": diff.mean(),
                                  "low": lo, "high": hi,
                                  "verdict": "higher" if lo > 0 else "lower" if hi < 0 else "no clear difference"})
    t = pd.DataFrame(rows)
    t["rank"] = t[t["model"] != CONTROL].groupby("dataset")["reward"].rank(ascending=False, method="min")
    t.round(4).to_csv(RESULTS / "comparison_8_models.csv", index=False)
    pd.DataFrame(pairs).round(4).to_csv(RESULTS / "coheratext_vs_each_model.csv", index=False)
    print(t[["dataset", "model", "examples", "rouge1_f1", "rouge2_f1", "rougeL_f1", "bertscore_f1", "words", "reward", "rank"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["score", "table"])
    p.add_argument("--dataset", nargs="+", choices=D.DATASETS, default=D.DATASETS)
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--model", nargs="+", choices=MODELS, default=MODELS)
    a = p.parse_args()
    if a.stage == "table":
        table()
    else:
        for name in a.dataset:
            score(name, a.limit, a.model)
