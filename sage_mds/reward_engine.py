"""Module 8: the shared multi-objective reward. Every component lies in [0, 1] and is logged separately."""
import re

import numpy as np

from .common import CFG, references
from .evidence_checker import facts, source_index, support

PARTS = ["rouge", "bertscore", "support", "coverage", "redundancy", "length"]


def redundancy(text):
    t = re.findall(r"[a-z0-9]+", text.lower())
    g = [tuple(t[i:i + 3]) for i in range(len(t) - 2)]
    return 1 - len(set(g)) / len(g) if g else 0.0


def length_penalty(text, lo, hi):
    n = len(text.split())
    return min(max(lo - n, n - hi, 0) / lo, 1.0)


class Reward:
    def __init__(self, clusters, off=(), weights=None):
        from rouge_score import rouge_scorer
        self.scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        self.w = {**CFG["reward"], **(weights or {}), **{k: 0.0 for k in off}}
        self.refs = {c["id"]: references(c) for c in clusters}
        self.src = {c["id"]: source_index(c["docs"]) for c in clusters}
        self.bert = None

    def _bertscore(self, texts, refs):
        if self.bert is None:
            from bert_score import BERTScorer
            self.bert = BERTScorer(model_type="distilbert-base-uncased", num_layers=5, lang="en", batch_size=32, device="cpu")
        return self.bert.score([t or "." for t in texts], refs)[2].clamp(0, 1).tolist()

    def parts(self, ids, texts):
        rows, best = [], []
        for i, t in zip(ids, texts):
            sc = [self.scorer.score(r, t) for r in self.refs[i]]
            vals = [np.mean([s[k].fmeasure for k in ("rouge1", "rouge2", "rougeL")]) for s in sc]
            k = int(np.argmax(vals)); best.append(self.refs[i][k])
            ok, n, _ = support(t, *self.src[i])
            want = facts(self.refs[i][k])
            rows.append({"rouge": vals[k], "support": ok / n if n else 0.5,  # a summary without facts earns no full marks
                         "coverage": len(want & facts(t)) / len(want) if want else vals[k],
                         "redundancy": redundancy(t), "length": length_penalty(t, *self.w["length_words"])})
        for r, b in zip(rows, self._bertscore(texts, best) if self.w["bertscore"] else [0.0] * len(rows)):
            r["bertscore"] = b
        return rows

    def total(self, r):
        w = self.w
        return (w["rouge"] * r["rouge"] + w["bertscore"] * r["bertscore"] + w["support"] * r["support"] + w["coverage"] * r["coverage"]
                - w["redundancy"] * r["redundancy"] - w["length"] * r["length"])
