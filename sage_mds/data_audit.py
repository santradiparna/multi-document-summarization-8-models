"""Module 1: audit of the NewsSumm data. Reads data/raw/newssumm_clusters.csv row by row; no article text is written.

Writes outputs/data_audit.json, data_audit.md, schema_report.csv and duplicate_report.csv.
"""
import json
from collections import Counter, defaultdict

import pandas as pd

from .cluster_builder import build_sets, norm_hash, rows
from .common import OUT


def scan():
    """Column statistics and groups of articles that are equal after removing case and punctuation."""
    n, filled, longest, words, splits, same = 0, Counter(), Counter(), defaultdict(int), Counter(), defaultdict(list)
    papers, topics, years = Counter(), Counter(), Counter()
    for r in rows():
        n += 1
        splits[r["split"]] += 1
        for k, v in r.items():
            v = (v or "").strip()
            filled[k] += bool(v)
            longest[k] = max(longest[k], len(v))
        for k in ("article_text", "human_summary"):
            words[k] += len(r[k].split())
        papers[r["newspaper_name"].strip().lower()] += 1
        topics[r["news_category"].strip().lower()] += 1
        years[r["published_date"][:4]] += 1
        same[norm_hash(r["article_text"])].append((r["row_id"], r["split"], r["heuristic_cluster_id"]))
    schema = pd.DataFrame([{"column": k, "rows": n, "missing": n - filled[k], "longest_value_characters": longest[k]} for k in longest])
    copies = pd.DataFrame([{"group": i, "row_id": a, "split": s, "cluster_id": c, "copies_in_group": len(g)}
                           for i, g in enumerate(x for x in same.values() if len(x) > 1) for a, s, c in g],
                          columns=["group", "row_id", "split", "cluster_id", "copies_in_group"])
    return {"records": n, "records_per_split": dict(splits), "missing_values": {k: n - filled[k] for k in longest},
            "mean_article_words": round(words["article_text"] / n, 1), "mean_summary_words": round(words["human_summary"] / n, 1),
            "newspaper_names": len(papers), "category_names": len(topics),
            "dates_outside_2000_2025": sum(n for y, n in years.items() if not "2000" <= y <= "2025"),
            "records_with_a_normalised_copy": len(copies)}, schema, copies


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    info, schema, copies = scan()
    info.update(build_sets())
    crossing = copies.groupby("group")["split"].agg(set) if len(copies) else []
    info["copy_groups_across_train_and_held_out"] = int(sum("train" in s and bool(s & {"validation", "test"}) for s in crossing))
    schema.to_csv(OUT / "schema_report.csv", index=False)
    copies.to_csv(OUT / "duplicate_report.csv", index=False)
    (OUT / "data_audit.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    u, k, p = info["usable_clusters"], info["test_kinds"], info["records_per_split"]
    (OUT / "data_audit.md").write_text(f"""# NewsSumm data audit

Input: the cleaned and clustered file with {info['records']:,} articles. Exact copies were already removed when it was made.

**Is it a multi-document dataset?** The release has no event ids and no summary per event. Each article has its own human
summary. We therefore built candidate clusters automatically (`sage_mds/cluster_builder.py`). They were not checked by people,
so the NewsSumm results are *exploratory multi-document results*.

| Check | Result |
|---|---|
| Articles in train / validation / test clusters | {p.get('train', 0):,} / {p.get('validation', 0):,} / {p.get('test', 0):,} |
| Articles without a partner, not used | {p.get('excluded-singleton', 0):,} |
| Usable clusters in train / validation / test | {u['train']:,} / {u['validation']:,} / {u['test']:,} |
| Training clusters removed because an article also occurs in validation or test | {info['train_clusters_removed_for_leakage']} |
| Test clusters: related / near copies / hardly related articles | {k.get('related', 0):,} / {k.get('near_copy', 0):,} / {k.get('unrelated', 0):,} |
| Articles with a copy that differs only in case or punctuation | {info['records_with_a_normalised_copy']:,} |
| Mean length of an article / a summary | {info['mean_article_words']} / {info['mean_summary_words']} words |
| Records dated outside 2000-2025 (the published range) | {info['dates_outside_2000_2025']:,} |
| Missing article texts / summaries | {info['missing_values']['article_text']} / {info['missing_values']['human_summary']} |

Splits are made by cluster (80/10/10), so articles about one event stay together. Near copies make up a large part of the test
clusters: for these, the task is close to single-document summarization.
""", encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
