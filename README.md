# SAGE-MDS RL: multi-document news summarization with reinforcement learning

SAGE-MDS RL (Salience-Aware Grounded Evidence for Multi-Document Summarization with Reinforcement Learning) is our proposed
three-agent model. This repository holds its code and compares it with seven models on four datasets, each reported separately:
**PEGASUS, BART, T5, PRIMERA, LED, BigBird-Pegasus** and **CoheraText**.

CoheraText is the model of M. Motghare, M. Agarwal, A. Agrawal, "Summarizing India's News: IndoSumm and CoheraText for
Multi-Document Abstractive Summarization", IETE Technical Review, 2026, https://doi.org/10.1080/02564602.2026.2703143. We found no
published weights, so it is our own re-implementation from the paper's equations.

**This is a pilot.** SAGE-MDS RL was trained on 480 clusters (supervised) and 80 clusters (RL) on a laptop CPU, not on the full dataset.

## Results by dataset

| Dataset | Task | Results | Test examples |
|---|---|---|---:|
| NewsSumm | multi-document | [outputs/newssumm](outputs/newssumm/README.md) | 200 |
| CNN/DailyMail | single-document | [outputs/cnn_dailymail](outputs/cnn_dailymail/README.md) | 100 |
| Newsroom | single-document | [outputs/newsroom](outputs/newsroom/README.md) | 100 |
| IndoSum | single-document, Indonesian | [outputs/indosum](outputs/indosum/README.md) | 100 |

All tables, including ablation, efficiency and the full test sets: [outputs/RESULTS.md](outputs/RESULTS.md).

### NewsSumm, five evaluation parameters

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 | Factual consistency |
|---|---:|---:|---:|---:|---:|
| PEGASUS | 0.398 | 0.144 | 0.235 | 0.799 | 0.677 |
| BART | 0.463 | 0.267 | 0.349 | 0.844 | 0.992 |
| T5 | 0.372 | 0.224 | 0.294 | 0.821 | 0.994 |
| PRIMERA | 0.429 | 0.166 | 0.255 | 0.811 | 0.744 |
| LED | 0.474 | 0.273 | 0.346 | 0.827 | 0.969 |
| BigBird-Pegasus | 0.212 | 0.032 | 0.152 | 0.681 | 0.246 |
| CoheraText | 0.512 | 0.306 | 0.391 | 0.853 | 0.989 |
| SAGE-MDS RL (proposed) | 0.501 | 0.289 | 0.384 | 0.848 | 0.986 |

### What the results show

- **NewsSumm:** CoheraText has the highest ROUGE and BERTScore, and SAGE-MDS RL is second. The difference between them is not
  statistically significant (ROUGE-L -0.007, 95% CI -0.023 to +0.009). In ROUGE-L, SAGE-MDS RL is significantly better than all six
  baselines. In BERTScore it is not significantly better than BART.
- **Much of this lead comes from training.** A plain T5 trained like CoheraText, but without CoheraText's modules, also reaches
  ROUGE-L 0.389. The six baselines were not trained on NewsSumm.
- **Reinforcement learning did not improve the scores.** After RL, no metric improved significantly on any dataset. On IndoSum,
  factual consistency fell from 0.921 to 0.874. The RL stage was very short (40 updates).
- **Ablation:** removing cross-document aggregation or the KL anchor lowers ROUGE-L by about 0.09. The other changes have no
  significant effect.
- **Other datasets:** the proposed model is not the best on any of them. BART leads on CNN/DailyMail, T5 on Newsroom and LED on
  IndoSum. IndoSum is Indonesian, and SAGE-MDS RL is weak there (ROUGE-L 0.147).

Factual consistency is an automatic proxy: the share of names and numbers in the summaries that occur in the source articles. It is
not a measure of truth, and copying the source raises it.

## Repository structure

```text
├── configs/              data.yaml, model.yaml, rl.yaml
├── data/
│   ├── raw/              original datasets (not included, see data/README.md)
│   ├── processed/        written by the code
│   └── splits/           frozen example ids, one folder per dataset
├── sage_mds/             the proposed model, one file per module
├── models/               the eight models, one file each
│   └── core/             data loading, generation loop and metrics shared by them
├── tests/                unit tests
├── outputs/
│   ├── newssumm/ cnn_dailymail/ newsroom/ indosum/     predictions, metrics and tables of each dataset
│   ├── ablation/         predictions and metrics of the ablation study
│   ├── full_test/        scores on the full test sets
│   ├── sft_best/ rl/     trained parts of SAGE-MDS RL before and after RL
│   └── tables/           tables across datasets
├── logs/                 training logs
├── requirements.txt
└── README.md
```

### Modules of SAGE-MDS RL (`sage_mds/`)

| Module | File |
|---|---|
| 1 Data audit | `data_audit.py` |
| 2 Clusters and splits | `cluster_builder.py` |
| 3 Preprocessing, document packing | `preprocess.py`, `document_packer.py` |
| 4 Salience and evidence selection (agent A1) | `salience_selector.py` |
| 5 Cross-document aggregation (agent A2) | `cross_document_encoder.py` |
| 6 Summary generator (agent A3) | `generator.py`, `inference.py` |
| 7 Supervised fine-tuning | `sft_trainer.py` |
| 8 Reward and reinforcement learning | `reward_engine.py`, `rl_trainer.py` |
| 9 Evidence checker | `evidence_checker.py` |
| 10 Evaluation, ablations, tables | `evaluate.py`, `ablations.py`, `tables.py` |

### Models (`models/`)

| File | Model | Weights |
|---|---|---|
| `sage_mds_rl.py` | SAGE-MDS RL (proposed) | trained here on top of `google/flan-t5-base`; included in `outputs/rl/` |
| `coheratext.py` | CoheraText | trained here on top of `google/flan-t5-base`; not included (67 MB), the training command creates them |
| `pegasus.py` | PEGASUS | `google/pegasus-multi_news` |
| `bart.py` | BART | `facebook/bart-large-cnn` |
| `t5.py` | T5 | `google/flan-t5-base` |
| `primera.py` | PRIMERA | `allenai/PRIMERA-multinews` |
| `led.py` | LED | `allenai/led-base-16384` |
| `bigbird_pegasus.py` | BigBird-Pegasus | `google/bigbird-pegasus-large-arxiv` |

`sage_selector_v1.py` is the first version of our model, an RL article selector followed by T5. The full test sets were scored with it.

## Run it

Put the datasets in `data/raw/` first (see [data/README.md](data/README.md)).

```bash
pip install -r requirements.txt
python -m unittest discover -s tests

# proposed model: audit, packing, supervised training, reinforcement learning
python -m sage_mds audit
python -m sage_mds pack
python -m sage_mds encode train validation ablation ablation_lead
python -m sage_mds sft
python -m sage_mds candidates
python -m sage_mds rl

# summaries for one dataset; the other datasets work the same way
python models/sage_mds_rl.py newssumm
python models/sage_mds_rl.py newssumm --sft
python models/coheratext.py train --steps 1000
python models/coheratext.py generate --dataset newssumm --limit 200
python models/bart.py --dataset newssumm --limit 200

# metrics and tables
python -m sage_mds score newssumm/SAGE_MDS_RL newssumm/CoheraText newssumm/BART
python -m sage_mds tables
```

Use `--limit 100` for the other three datasets and `--limit 0` for a full test set. Set `SAGE_WORK` to write a new run to another folder.

## CoheraText: differences from the paper

| Part | Paper | Here |
|---|---|---|
| Backbone | PEGASUS tokenizer | Flan-T5-base and its tokenizer |
| Trained parts | no frozen parts mentioned | new modules and LoRA (rank 16) on the decoder; the pretrained encoder is frozen |
| Training data | IndoSumm, up to 10 epochs, batch 32, A100 GPU | 1,000 NewsSumm clusters, 1 pass, effective batch 4, laptop CPU |
| Learning rate | 5e-5 | 3e-4 for new modules, 1e-3 for LoRA |
| Input and output length | 8,192 and 256 tokens | up to 5 documents of 384 tokens, and 128 tokens |
| Sentence vectors | each sentence encoded alone | averaged from token states that saw the whole document |
| Alignment (4.3) | Concat(H_i, A_ij) | A_ij averaged over the other documents first, because their number varies |
| Link to the decoder | not specified | aligned sentence vectors are added to the token states the decoder reads |
| Memory (4.4) | memory matrix M | 16 slots, filled by attention over the cluster's sentences |
| Output (4.5) | the printed equation uses h̃ | uses the fused state ĥ, otherwise the gate would have no effect |
| Factual loss (4.6) | BERTScore-based | BERTScore's formula on the backbone's own embeddings, so that it can be trained through |
| λ1 and λ2 | not given | 0.1 and 0.1 |
| Near-duplicate removal | MinHash and cosine similarity | exact Jaccard similarity on 5-word phrases, threshold 0.8 |

## Limitations

- NewsSumm has no event ids and no summary per event. Its clusters were built automatically and were not checked by people.
- SAGE-MDS RL and CoheraText were trained on NewsSumm. The six baselines are published checkpoints without that training, so part
  of the difference on NewsSumm comes from training and not from the architecture.
- The two trained models used different amounts of data: SAGE-MDS RL 560 clusters for its generator, CoheraText 1,000.
- SAGE-MDS RL reads at most 384 tokens of selected sentences. The baselines read 1,024 or 4,096 tokens.
- One seed (42). No human evaluation. Peak GPU memory was not measured.
- Scores cannot be compared with the CoheraText paper, which tests on IndoSumm (Indian news in English). IndoSum here is Indonesian.
