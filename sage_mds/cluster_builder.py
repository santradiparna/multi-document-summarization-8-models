"""Module 2: event clusters, leakage-safe 80/10/10 splits and the frozen training, validation and test sets.

NewsSumm has no event ids and no summary per event. Articles of the same day whose headlines are similar (TF-IDF of
character 3-5 grams, cosine >= 0.55) form a candidate cluster. These clusters are automatic and not checked by people.
Every article keeps its own human summary; all summaries of a cluster serve as references.

  python -m sage_mds.cluster_builder "data/raw/NewsSumm Dataset.xlsx"    writes data/raw/newssumm_clusters.csv
"""
import csv
import hashlib
import random
import re
import sys
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

from .common import CFG, PROCESSED, RAW, SPLITS, split_ids, write_jsonl

csv.field_size_limit(10**9)
CLUSTERS = RAW / "newssumm_clusters.csv"
THRESHOLD = 0.55


def norm_hash(text):
    return hashlib.sha1(" ".join(re.findall(r"[a-z0-9]+", text.lower())).encode()).hexdigest()


def trigrams(text):
    t = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(t[i:i + 3]) for i in range(len(t) - 2)}


def jaccard(a, b):
    return len(a & b) / max(len(a | b), 1)


def cluster_kind(articles):
    """near_copy: every pair is almost identical (trigram Jaccard). unrelated: some article shares almost nothing with the others. Else related."""
    g = [trigrams(a) for a in articles]
    pairs = {(i, j): jaccard(g[i], g[j]) for i, j in combinations(range(len(g)), 2)}
    if min(pairs.values()) >= CFG["near_copy_from"]:
        return "near_copy"
    best = [max(v for k, v in pairs.items() if i in k) for i in range(len(g))]
    return "unrelated" if min(best) < CFG["unrelated_below"] else "related"


def clean(frame):
    """Drop records without usable text, headline or date, and exact copies of an article."""
    frame = frame.rename(columns=lambda c: str(c).strip())
    for c in ("article_text", "human_summary", "headline"):
        frame[c] = frame[c].fillna("").astype(str).str.strip()
    day = lambda v: pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(v)) if isinstance(v, (int, float, np.number)) and not pd.isna(v) else pd.to_datetime(v, errors="coerce")
    frame["published_date"] = frame["published_date"].map(day)
    keep = (frame["article_text"].str.len().ge(100) & frame["human_summary"].str.len().ge(20)
            & frame["headline"].str.len().ge(10) & frame["published_date"].notna())
    frame = frame[keep].copy()
    frame["article_hash"] = frame["article_text"].map(lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest())
    frame = frame.drop_duplicates(subset=["article_hash"], keep="first").reset_index(drop=True)
    frame["row_id"] = np.arange(len(frame))
    return frame


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def cluster(frame):
    """Link similar headlines of the same day; connected headlines form one cluster."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=50000).fit_transform(frame["headline"].tolist())
    union = UnionFind(len(frame))
    for _, day in frame.groupby(frame["published_date"].dt.date, sort=False):
        at = day.index.to_numpy()
        for start in range(0, len(at) if len(at) > 1 else 0, 256):
            block = at[start:start + 256]
            for a, b in zip(*np.where(cosine_similarity(matrix[block], matrix[at]) >= THRESHOLD)):
                if start + a < b:
                    union.union(int(block[a]), int(at[b]))
    roots = pd.Series([union.find(i) for i in range(len(frame))])
    number = {r: f"HEUR-{i:06d}" for i, r in enumerate(roots.unique())}
    frame["heuristic_cluster_id"] = roots.map(number).to_numpy()
    return frame


def split(frame):
    """80/10/10 by cluster, so articles about one event never fall into two splits."""
    size = frame.groupby("heuristic_cluster_id").size()
    ids = size[size >= 2].index.to_numpy(copy=True).astype(object)
    np.random.default_rng(CFG["seed"]).shuffle(ids)
    a, b = int(len(ids) * 0.8), int(len(ids) * 0.8) + int(len(ids) * 0.1)
    place = {**dict.fromkeys(ids[:a], "train"), **dict.fromkeys(ids[a:b], "validation"), **dict.fromkeys(ids[b:], "test")}
    frame["split"] = frame["heuristic_cluster_id"].map(place).fillna("excluded-singleton")
    return frame


def rows():
    with open(CLUSTERS, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def build_sets():
    """Write data/processed/{train,validation,test}.jsonl and the frozen id lists. Returns counts for the audit."""
    groups = {}
    for r in rows():
        if r["split"] in ("train", "validation", "test") and r["article_text"].strip():
            groups.setdefault((r["split"], r["heuristic_cluster_id"]), []).append(
                {"text": r["article_text"].strip(), "summary": r["human_summary"].strip(), "source": r["newspaper_name"].strip(),
                 "date": r["published_date"].strip(), "headline": r["headline"].strip(), "category": r["news_category"].strip()})
    held_out = {norm_hash(a["text"]) for (s, _), arts in groups.items() if s != "train" for a in arts}
    clusters, info, leaked = {"train": [], "validation": [], "test": []}, {}, 0
    for (s, cid), arts in sorted(groups.items()):
        if len(arts) < 2 or not any(a["summary"] for a in arts):
            continue
        if s == "train" and any(norm_hash(a["text"]) in held_out for a in arts):
            leaked += 1
            continue
        clusters[s].append({"id": cid, "docs": arts})
    info["train_clusters_removed_for_leakage"] = leaked
    info["usable_clusters"] = {k: len(v) for k, v in clusters.items()}
    rng, picked = random.Random(CFG["seed"]), {}
    for s, n in (("train", CFG["train_clusters"]), ("validation", CFG["val_clusters"])):
        pool, chosen, skipped = clusters[s][:], [], Counter()
        rng.shuffle(pool)
        for c in pool:
            if len(chosen) == n:
                break
            c["kind"] = cluster_kind([d["text"] for d in c["docs"]])
            if c["kind"] == "unrelated":  # one article's summary is not a reference for unrelated articles
                skipped["unrelated"] += 1
                continue
            chosen.append(c)
        picked[s] = chosen
        info[f"{s}_sample"] = {"kept": len(chosen), "skipped": dict(skipped), "kinds": dict(Counter(c["kind"] for c in chosen))}
    for c in clusters["test"]:  # the test split is kept complete
        c["kind"] = cluster_kind([d["text"] for d in c["docs"]])
    picked["test"] = clusters["test"]
    info["test_kinds"] = dict(Counter(c["kind"] for c in clusters["test"]))
    ids = [c["id"] for c in clusters["test"]]
    rng.shuffle(ids)
    (SPLITS / "newssumm").mkdir(parents=True, exist_ok=True)
    for name, cs in picked.items():
        write_jsonl(PROCESSED / f"{name}.jsonl", cs)
        freeze(name, [c["id"] for c in cs])
    freeze("ablation", sorted(ids[:CFG["ablation_clusters"]]))
    return info


def freeze(name, ids):
    """Id lists are written once. A later run that gives other ids stops, because results would not be comparable."""
    path = SPLITS / "newssumm" / f"{name}_ids.txt"
    if path.exists() and split_ids("newssumm", name) != ids:
        raise RuntimeError(f"{path} differs from the new selection. Delete it only if you want new splits.")
    path.write_text("\n".join(ids), encoding="utf-8")


if __name__ == "__main__":
    split(cluster(clean(pd.read_excel(sys.argv[1], sheet_name=0)))).to_csv(CLUSTERS, index=False)
