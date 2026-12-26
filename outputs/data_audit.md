# NewsSumm data audit

Input: the cleaned and clustered file with 311,396 articles. Exact copies were already removed when it was made.

**Is it a multi-document dataset?** The release has no event ids and no summary per event. Each article has its own human
summary. We therefore built candidate clusters automatically (`sage_mds/cluster_builder.py`). They were not checked by people,
so the NewsSumm results are *exploratory multi-document results*.

| Check | Result |
|---|---|
| Articles in train / validation / test clusters | 44,523 / 5,609 / 5,549 |
| Articles without a partner, not used | 255,715 |
| Usable clusters in train / validation / test | 18,320 / 2,293 / 2,294 |
| Training clusters removed because an article also occurs in validation or test | 28 |
| Test clusters: related / near copies / hardly related articles | 1,004 / 1,109 / 181 |
| Articles with a copy that differs only in case or punctuation | 15,966 |
| Mean length of an article / a summary | 335.0 / 96.1 words |
| Records dated outside 2000-2025 (the published range) | 4,343 |
| Missing article texts / summaries | 0 / 0 |

Splits are made by cluster (80/10/10), so articles about one event stay together. Near copies make up a large part of the test
clusters: for these, the task is close to single-document summarization.
