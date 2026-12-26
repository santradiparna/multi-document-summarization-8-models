"""Module 4, agent A1: importance score of every sentence and evidence selection within a token budget.

I(s) = sum_k w_k * feature_k. The score is computed again after every pick, because novelty depends on what is already
selected. The weights are a softmax policy trained with REINFORCE on the training split; the reward is the ROUGE-2
recall of the selected text plus the recall of the names and numbers in the reference. Because the budget is fixed,
recall cannot be raised by selecting more text. Every article contributes at least one sentence before any contributes two.
"""
import re

import numpy as np

from .common import references
from .evidence_checker import facts
from .preprocess import sentences

FEATURES = ["relevance", "facts", "recency", "novelty", "agreement", "position"]
HAND = np.array([1.0, 0.5, 0.1, 1.0, 0.5, 1.0])  # alpha, beta, gamma, delta, then agreement and lead position


class SalienceSelector:
    def __init__(self, tok, budget, max_sentences=60, weights=None):
        self.tok, self.budget, self.max_sentences = tok, budget, max_sentences
        self.w = HAND.copy() if weights is None else np.asarray(weights, float)

    def features(self, cluster):
        """Sentence table for one cluster. Exact repeats are dropped but still counted as cross-document agreement."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        rows, seen = [], {}
        docs = sorted(cluster["docs"], key=lambda d: d["date"])
        per_doc = max(self.max_sentences // len(docs), 6)
        for d, doc in enumerate(docs):
            for i, s in enumerate(sentences(doc["text"])[:per_doc]):
                key = " ".join(re.findall(r"\w+", s.lower()))
                if key in seen:
                    seen[key]["docs"].add(d)
                    continue
                seen[key] = {"text": s, "doc": d, "pos": i, "docs": {d}}
                rows.append(seen[key])
        if not rows:
            rows = [{"text": docs[0]["text"][:2000], "doc": 0, "pos": 0, "docs": {0}}]
        try:
            X = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform([r["text"] for r in rows]).toarray()
        except ValueError:  # only stop words
            X = np.ones((len(rows), 1))
        sim = X @ X.T
        c = X.mean(0)
        rel = X @ (c / max(np.linalg.norm(c), 1e-9))
        n_facts = np.array([len(facts(r["text"])) for r in rows], float)
        for i, r in enumerate(rows):  # sentences in other documents that say nearly the same thing
            r["docs"] |= {rows[j]["doc"] for j in np.flatnonzero(sim[i] >= 0.6)}
        nd = max(len(docs), 2)
        F = np.stack([rel / max(rel.max(), 1e-9), n_facts / max(n_facts.max(), 1), np.array([r["doc"] for r in rows]) / (nd - 1),
                      np.zeros(len(rows)), np.array([(len(r["docs"]) - 1) / (nd - 1) for r in rows]),
                      np.array([1 / (1 + r["pos"]) for r in rows])], 1)
        lens = np.array([len(x) for x in self.tok([r["text"] for r in rows], add_special_tokens=False)["input_ids"]]) + 1
        return rows, F, sim, lens, len(docs)

    def select(self, table, rng=None):
        """Greedy selection, or sampling when rng is given (then also returns d log pi / d w)."""
        rows, F, sim, lens, n_docs = table
        left = self.budget - 8 - 6 * n_docs  # room for the prompt and document markers
        chosen, grad, maxsim = [], np.zeros(len(self.w)), np.zeros(len(rows))
        free = np.ones(len(rows), bool)
        missing = set(range(n_docs))
        while True:
            ok = free & (lens <= left)
            if missing:  # every article contributes at least one sentence before any contributes more
                must = ok & np.isin([r["doc"] for r in rows], list(missing))
                if must.any():
                    ok = must
                else:
                    missing = set()
            idx = np.flatnonzero(ok)
            if not len(idx):
                break
            f = F[idx].copy()
            f[:, 3] = 1 - maxsim[idx]
            z = f @ self.w * 3
            if rng is None:
                k = int(np.argmax(z))
            else:
                p = np.exp(z - z.max()); p /= p.sum()
                k = int(rng.choice(len(idx), p=p))
                grad += 3 * (f[k] - p @ f)
            j = idx[k]
            chosen.append(j); free[j] = False; left -= lens[j]
            missing.discard(rows[j]["doc"])
            maxsim = np.maximum(maxsim, sim[j])
        return sorted(chosen, key=lambda j: (rows[j]["doc"], rows[j]["pos"])), grad


def packing_reward(rows, chosen, refs, cov_w):
    text = " ".join(rows[j]["text"] for j in chosen).lower()
    big = lambda s: {tuple(t[i:i + 2]) for t in [re.findall(r"[a-z0-9]+", s.lower())] for i in range(len(t) - 1)}
    have = big(text)
    r2 = max(len(have & b) / max(len(b), 1) for b in map(big, refs))
    want = set().union(*(facts(r) for r in refs))
    got = facts(" ".join(rows[j]["text"] for j in chosen))
    return (1 - cov_w) * r2 + cov_w * (len(want & got) / len(want) if want else r2)


def train_packer(packer, clusters, epochs, lr, cov_w, seed, log):
    rng = np.random.default_rng(seed)
    tables = [(packer.features(c), references(c)) for c in clusters]
    tables = [t for t in tables if t[0][3].sum() > packer.budget]  # nothing to learn when everything fits
    history = []
    for ep in range(epochs):
        for i in rng.permutation(len(tables)):
            table, refs = tables[i]
            draws = [packer.select(table, rng) for _ in range(4)]
            R = np.array([packing_reward(table[0], c, refs, cov_w) for c, _ in draws])
            packer.w += lr * sum((r - R.mean()) * g for r, (_, g) in zip(R, draws)) / 4
            history.append(R.mean())
        log(f"packer epoch {ep + 1}: reward {np.mean(history[-len(tables):]):.4f} weights {np.round(packer.w, 3).tolist()}")
    return history, len(tables)
