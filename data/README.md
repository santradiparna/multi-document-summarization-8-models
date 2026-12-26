# Data

The article texts are not in this repository, because each dataset has its own licence.

| Folder | Content |
|---|---|
| `raw/` | put the original files here (or set the environment variable `MDS_DATA` to their folder) |
| `processed/` | written by the code: clusters and shared test examples |
| `splits/<dataset>/` | frozen example ids, one folder per dataset |

## Files expected in `raw/`

| File | How to get it |
|---|---|
| `NewsSumm Dataset.xlsx` | https://zenodo.org/records/17670865 |
| `newssumm_clusters.csv` | `python -m sage_mds.cluster_builder "data/raw/NewsSumm Dataset.xlsx"` |
| `newssumm_test.jsonl.gz`, `newssumm_train.jsonl.gz` | the same clusters in the line format below (needed by `models/`) |
| `cnn_dailymail_test.jsonl.gz`, `newsroom_test.jsonl.gz`, `indosum_test.jsonl.gz` | official test sets, converted to the line format below |

Line format: `{"id": "...", "articles": ["...", "..."], "references": ["..."]}`

## Split files

| File | Use |
|---|---|
| `newssumm/train_ids.txt`, `validation_ids.txt`, `test_ids.txt` | clusters of the 80/10/10 split used by SAGE-MDS RL |
| `newssumm/ablation_ids.txt` | 120 test clusters of the ablation study |
| `<dataset>/shared_ids.txt` | the test examples on which all eight models are compared |