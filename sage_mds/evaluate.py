"""Module 10: metrics from saved predictions, and paired statistics.

ROUGE, coverage, copying and repetition come from models/core/metrics.py, the scorer used for all other models.
Factual consistency is a proxy: the share of names and numbers in the summaries that occur in the source articles.
"""
import re

import numpy as np
import pandas as pd

from .common import load_split, read_jsonl, references, result_path
from .evidence_checker import facts, names, numbers, source_index, support
from .reward_engine import redundancy


def _row(job):
    """All text-overlap measures of one summary. Runs in a worker process."""
    from core.metrics import lexical
    from rouge_score import rouge_scorer
    p, c, stem = job
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=stem)
    lsum = rouge_scorer.RougeScorer(["rougeLsum"], use_stemmer=stem, split_summaries=False)
    lines = lambda t: "\n".join(re.split(r"(?<=[.!?])\s+", t))
    t = p["prediction"]
    refs, src = references(c), "\n\n".join(d["text"] for d in c["docs"])
    ok, n, bad = support(t, *source_index(c["docs"]))
    rf, tk = facts(" \n ".join(refs)), re.findall(r"[a-z0-9]+", t.lower())
    g2 = list(zip(tk, tk[1:])); s2 = re.findall(r"[a-z0-9]+", src.lower()); s2 = set(zip(s2, s2[1:]))
    best = max(refs, key=lambda r: scorer.score(r, t)["rougeL"].fmeasure)
    return {"id": p["id"], **lexical(scorer, t, refs, src),
                 "rougeLsum_f1": max(lsum.score(lines(r), lines(t))["rougeLsum"].fmeasure for r in refs),
                 "facts": n, "facts_supported": ok, "all_supported": float(not bad), "unsupported": "; ".join(bad),
                 "unsup_numbers": len(numbers(t) - source_index(c["docs"])[1]), "numbers": len(numbers(t)), "names": len(names(t)),
                 "fact_recall": len(rf & facts(t)) / len(rf) if rf else np.nan,
                 "best_ref_fact_recall": len(facts(best) & facts(t)) / len(facts(best)) if facts(best) else np.nan,
                 "repeated_trigrams": redundancy(t), "distinct1": len(set(tk)) / max(len(tk), 1), "distinct2": len(set(g2)) / max(len(g2), 1),
                 "novel2": np.mean([g not in s2 for g in g2]) if g2 else np.nan, "compression": len(src.split()) / max(len(t.split()), 1),
                 "kind": c["kind"], "docs": len(c["docs"]), "sources": len({d["source"].lower() for d in c["docs"]}),
                 "source_words": len(src.split()), "category": c["docs"][0]["category"], "year": c["docs"][0]["date"][:4], "seconds": p.get("seconds", np.nan)}


def bertscore(texts, refs, dataset):
    """Precision, recall and F1 from the reference with the best F1. IndoSum needs a multilingual model."""
    from bert_score import BERTScorer
    name, layer, lang = ("bert-base-multilingual-cased", 9, "id") if dataset == "indosum" else ("distilbert-base-uncased", 5, "en")
    s = BERTScorer(model_type=name, num_layers=layer, lang=lang, batch_size=16, device="cpu")
    pairs = [(i, t, r) for i, (t, rs) in enumerate(zip(texts, refs)) if t.strip() for r in rs if r.strip()]
    best = np.zeros((len(texts), 3))
    for (i, _, _), v in zip(pairs, zip(*(x.tolist() for x in s.score([p[1] for p in pairs], [p[2] for p in pairs])))):
        if v[2] > best[i, 2]:
            best[i] = v
    return best


def score(tag, workers=2):
    """tag is <dataset>/<system>, or ablation/<system> for the 120 clusters of the ablation study."""
    from concurrent.futures import ProcessPoolExecutor

    from core.metrics import WEIGHTS
    group = tag.split("/")[0]
    target = result_path(tag, "metrics")
    target.parent.mkdir(parents=True, exist_ok=True)
    clusters = {c["id"]: c for c in load_split("test" if group in ("newssumm", "ablation") else f"shared_{group}")}
    preds = read_jsonl(result_path(tag, "predictions"))
    with ProcessPoolExecutor(workers) as ex:
        f = pd.DataFrame(ex.map(_row, [(p, clusters[p["id"]], group != "indosum") for p in preds], chunksize=8))
    f[["bertscore_precision", "bertscore_recall", "bertscore_f1"]] = bertscore([p["prediction"] for p in preds], [references(clusters[p["id"]]) for p in preds], group)
    f["composite"] = sum(w * f[k] for k, w in WEIGHTS.items())
    f.sort_values("id").to_csv(target, index=False, float_format="%.6g")
    print(tag, len(f), f[["rouge1_f1", "rouge2_f1", "rougeL_f1", "bertscore_f1", "words"]].mean().round(4).to_dict(), flush=True)


def load_metrics(tag, ids=None):
    f = pd.read_csv(result_path(tag, "metrics"), keep_default_na=False, na_values=[""]).set_index("id")
    return f if ids is None else f.loc[ids]


def support_rate(f):
    return f.facts_supported.sum() / max(f.facts.sum(), 1)


def paired(a, b, metric, seed=42, n=5000):
    """Mean difference a - b with a paired bootstrap 95% interval, a sign-flip p-value and the effect size dz."""
    rng, ids = np.random.default_rng(seed), a.index.intersection(b.index)
    if metric == "support":  # pooled ratio: resample clusters
        A, B = a.loc[ids, ["facts_supported", "facts"]].to_numpy(float), b.loc[ids, ["facts_supported", "facts"]].to_numpy(float)
        diff = A[:, 0].sum() / A[:, 1].sum() - B[:, 0].sum() / B[:, 1].sum()
        boot, null = [], []
        for _ in range(n):
            k = rng.integers(0, len(ids), len(ids)); x, y = A[k].sum(0), B[k].sum(0)
            boot.append(x[0] / x[1] - y[0] / y[1])
            s = rng.random(len(ids)) < 0.5
            x, y = np.where(s[:, None], A, B).sum(0), np.where(s[:, None], B, A).sum(0)
            null.append(x[0] / x[1] - y[0] / y[1])
        dz = np.nan
    else:
        d = a.loc[ids, metric].to_numpy(float) - b.loc[ids, metric].to_numpy(float)
        d = d[~np.isnan(d)]
        diff = d.mean()
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
        null = [(d * rng.choice([-1, 1], len(d))).mean() for _ in range(n)]
        dz = diff / d.std(ddof=1) if d.std() else 0.0
    p = (np.sum(np.abs(null) >= abs(diff) - 1e-15) + 1) / (n + 1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n": len(ids), "diff": diff, "lo": lo, "hi": hi, "p": p, "dz": dz}


def holm(ps):
    order, out, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, ps[i] * (len(ps) - k)))
        out[i] = run
    return out
