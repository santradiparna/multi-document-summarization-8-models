"""Compare the eight models on the full test sets of NewsSumm, CNN/DailyMail and IndoSum.

  python models/full_test.py collect <seven_model_scores> <coheratext_results>   writes outputs/full_test/scores/<dataset>.csv.gz
  python models/full_test.py table                                              writes the comparison tables from those files

Newsroom is left out: the seven models were scored on 5,000 of its 108,633 test examples.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from core import data as D

MODELS = ["CoheraText", "SAGE selector v1", "BART", "LED", "T5", "PEGASUS", "PRIMERA", "BigBird-Pegasus"]
SIZES = {"newssumm": 2294, "cnn_dailymail": 11490, "indosum": 18774}
METRICS = ["rouge1_f1", "rouge2_f1", "rougeL_f1", "bertscore_f1", "reward"]
OUT = D.OUTPUT / "full_test"


def collect(seven: Path, cohera: Path) -> None:
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    for d, n in SIZES.items():
        frames, ids = [], None
        for m in MODELS:
            path = (cohera / d / "CoheraText.csv") if m == "CoheraText" else (seven / d / f"{D.slug(m)}.csv")
            f = pd.read_csv(path, dtype={"id": str}).set_index("id")[METRICS]
            if len(f) != n or not f.index.is_unique or f.isna().any().any():
                raise RuntimeError(f"{path}: expected {n} complete, unique examples, found {len(f)}")
            ids = f.index if ids is None else ids
            if set(ids) != set(f.index):
                raise RuntimeError(f"{path}: different examples")
            frames.append(f.loc[ids].round(4).assign(model=m))
        pd.concat(frames).reset_index()[["model", "id", *METRICS]].to_csv(OUT / "scores" / f"{d}.csv.gz", index=False)
        print(f"{d}: {len(MODELS)} models, {n} examples each", flush=True)


def interval(x: np.ndarray, draws: int = 1000) -> tuple[float, float]:
    """95% bootstrap interval of the mean."""
    rng = np.random.default_rng(D.SEED)
    means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(draws)]
    return tuple(np.percentile(means, [2.5, 97.5]))


def table() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, pairs = [], []
    for d, n in SIZES.items():
        path = OUT / "scores" / f"{d}.csv.gz"
        if not path.exists():
            continue
        s = {m: f.set_index("id")[METRICS] for m, f in pd.read_csv(path, dtype={"id": str}).groupby("model")}
        ours = s["CoheraText"]
        for m in MODELS:
            rows.append({"dataset": D.LABEL[d], "model": m, "examples": n, **s[m].mean()})
            if m != "CoheraText":
                for k in METRICS:
                    diff = (ours[k] - s[m][k].loc[ours.index]).to_numpy()
                    lo, hi = interval(diff)
                    pairs.append({"dataset": D.LABEL[d], "compared_with": m, "metric": k, "difference": diff.mean(), "low": lo,
                                  "high": hi, "verdict": "higher" if lo > 0 else "lower" if hi < 0 else "no clear difference"})
    t, p = pd.DataFrame(rows), pd.DataFrame(pairs)
    t["rank"] = t.groupby("dataset")["reward"].rank(ascending=False, method="min").astype(int)
    t.round(4).to_csv(OUT / "comparison_8_models_full_test.csv", index=False)
    p.round(4).to_csv(OUT / "coheratext_vs_each_model_full_test.csv", index=False)
    return t, p


if __name__ == "__main__":
    if sys.argv[1:2] == ["collect"] and len(sys.argv) == 4:
        collect(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1:] == ["table"]:
        print(table()[0].round(4).to_string(index=False))
    else:
        sys.exit(__doc__)
