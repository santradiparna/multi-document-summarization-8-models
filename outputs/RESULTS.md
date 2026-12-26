# All result tables

Scores are on a 0-1 scale. Every model is scored on the same 200 (NewsSumm) or 100 (other datasets) random test examples (seed 42) with the same code
(`sage_mds/evaluate.py`). **Factual consistency is an automatic proxy**: the share of names and numbers in the summaries that occur
in the source articles. It cannot find a wrong relation between correct names, and copying the source raises it.

Scores of different datasets are never averaged. `Not Run` marks an experiment that was not done.

## Table 1. Main performance comparison

### NewsSumm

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

### CNN/DailyMail

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 | Factual consistency |
|---|---:|---:|---:|---:|---:|
| PEGASUS | 0.340 | 0.125 | 0.203 | 0.793 | 0.786 |
| BART | 0.449 | 0.220 | 0.316 | 0.833 | 0.988 |
| T5 | 0.405 | 0.193 | 0.292 | 0.822 | 0.997 |
| PRIMERA | 0.351 | 0.130 | 0.206 | 0.797 | 0.791 |
| LED | 0.381 | 0.180 | 0.246 | 0.814 | 0.998 |
| BigBird-Pegasus | 0.134 | 0.016 | 0.103 | 0.664 | 0.252 |
| CoheraText | 0.418 | 0.201 | 0.284 | 0.824 | 0.997 |
| SAGE-MDS RL (proposed) | 0.383 | 0.173 | 0.268 | 0.811 | 0.987 |

### Newsroom

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 | Factual consistency |
|---|---:|---:|---:|---:|---:|
| PEGASUS | 0.194 | 0.071 | 0.139 | 0.754 | 0.761 |
| BART | 0.259 | 0.112 | 0.200 | 0.769 | 0.968 |
| T5 | 0.325 | 0.206 | 0.293 | 0.785 | 0.993 |
| PRIMERA | 0.195 | 0.070 | 0.139 | 0.751 | 0.746 |
| LED | 0.236 | 0.151 | 0.203 | 0.762 | 0.951 |
| BigBird-Pegasus | 0.090 | 0.008 | 0.073 | 0.652 | 0.190 |
| CoheraText | 0.268 | 0.175 | 0.233 | 0.779 | 0.986 |
| SAGE-MDS RL (proposed) | 0.247 | 0.149 | 0.215 | 0.765 | 0.991 |

### IndoSum

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 | Factual consistency |
|---|---:|---:|---:|---:|---:|
| PEGASUS | 0.036 | 0.008 | 0.032 | 0.623 | 0.309 |
| BART | 0.474 | 0.383 | 0.441 | 0.789 | 0.991 |
| T5 | 0.345 | 0.257 | 0.323 | 0.718 | 0.985 |
| PRIMERA | 0.046 | 0.012 | 0.038 | 0.634 | 0.349 |
| LED | 0.550 | 0.474 | 0.517 | 0.797 | 0.994 |
| BigBird-Pegasus | 0.004 | 0.000 | 0.004 | 0.554 | 0.117 |
| CoheraText | 0.280 | 0.174 | 0.261 | 0.703 | 0.944 |
| SAGE-MDS RL (proposed) | 0.159 | 0.082 | 0.147 | 0.647 | 0.874 |

## Table 1 on the full test sets

SAGE selector v1 is the first version of our model: it only selects articles and then uses T5. The three-agent model in Table 1 has
not been run on the full test sets, and factual consistency was not measured there.

### NewsSumm (2,294 examples)

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 | Combined score |
|---|---:|---:|---:|---:|---:|
| CoheraText | 0.507 | 0.296 | 0.384 | 0.852 | 0.427 |
| SAGE selector v1 | 0.324 | 0.189 | 0.261 | 0.814 | 0.307 |
| BART | 0.470 | 0.271 | 0.356 | 0.845 | 0.398 |
| LED | 0.472 | 0.263 | 0.342 | 0.829 | 0.393 |
| T5 | 0.371 | 0.220 | 0.292 | 0.818 | 0.328 |
| PEGASUS | 0.395 | 0.134 | 0.230 | 0.798 | 0.342 |
| PRIMERA | 0.423 | 0.162 | 0.252 | 0.809 | 0.362 |
| BigBird-Pegasus | 0.219 | 0.033 | 0.153 | 0.689 | 0.223 |

### CNN/DailyMail (11,490 examples)

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 | Combined score |
|---|---:|---:|---:|---:|---:|
| CoheraText | 0.391 | 0.174 | 0.269 | 0.813 | 0.351 |
| SAGE selector v1 | 0.390 | 0.178 | 0.278 | 0.813 | 0.349 |
| BART | 0.445 | 0.213 | 0.309 | 0.830 | 0.393 |
| LED | 0.363 | 0.158 | 0.229 | 0.803 | 0.322 |
| T5 | 0.390 | 0.178 | 0.278 | 0.813 | 0.349 |
| PEGASUS | 0.333 | 0.113 | 0.197 | 0.790 | 0.324 |
| PRIMERA | 0.347 | 0.124 | 0.208 | 0.796 | 0.333 |
| BigBird-Pegasus | 0.140 | 0.016 | 0.104 | 0.671 | 0.184 |

### IndoSum (18,774 examples)

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 | Combined score |
|---|---:|---:|---:|---:|---:|
| CoheraText | 0.331 | 0.221 | 0.309 | 0.720 | 0.345 |
| SAGE selector v1 | 0.370 | 0.283 | 0.349 | 0.727 | 0.372 |
| BART | 0.500 | 0.413 | 0.467 | 0.800 | 0.473 |
| LED | 0.594 | 0.522 | 0.562 | 0.814 | 0.555 |
| T5 | 0.370 | 0.283 | 0.349 | 0.727 | 0.372 |
| PEGASUS | 0.042 | 0.010 | 0.035 | 0.624 | 0.123 |
| PRIMERA | 0.049 | 0.014 | 0.040 | 0.632 | 0.129 |
| BigBird-Pegasus | 0.004 | 0.000 | 0.004 | 0.553 | 0.085 |

## Table 2. SAGE-MDS RL before and after reinforcement learning

### NewsSumm

| Metric | Before RL | After RL | Difference | Relative change (%) | 95% CI low | 95% CI high | Adjusted p-value |
|---|---:|---:|---:|---:|---:|---:|---:|
| ROUGE-1 F1 | 0.506 | 0.501 | -0.005 | -0.937 | -0.015 | +0.006 | 1.000 |
| ROUGE-2 F1 | 0.295 | 0.289 | -0.006 | -2.029 | -0.016 | +0.004 | 1.000 |
| ROUGE-L F1 | 0.386 | 0.384 | -0.002 | -0.470 | -0.011 | +0.008 | 1.000 |
| BERTScore F1 | 0.850 | 0.848 | -0.002 | -0.216 | -0.005 | +0.002 | 1.000 |
| Factual consistency | 0.982 | 0.986 | +0.004 | 0.381 | -0.002 | +0.010 | 1.000 |
| Fact coverage | 0.465 | 0.459 | -0.006 | -1.272 | -0.023 | +0.012 | 1.000 |
| Redundancy | 0.122 | 0.146 | +0.024 | 19.388 | -0.001 | +0.048 | 0.468 |

### CNN/DailyMail

| Metric | Before RL | After RL | Difference | Relative change (%) | 95% CI low | 95% CI high | Adjusted p-value |
|---|---:|---:|---:|---:|---:|---:|---:|
| ROUGE-1 F1 | 0.387 | 0.383 | -0.004 | -0.985 | -0.022 | +0.015 | 1.000 |
| ROUGE-2 F1 | 0.181 | 0.173 | -0.008 | -4.272 | -0.023 | +0.008 | 1.000 |
| ROUGE-L F1 | 0.275 | 0.268 | -0.008 | -2.759 | -0.023 | +0.008 | 1.000 |
| BERTScore F1 | 0.813 | 0.811 | -0.002 | -0.223 | -0.008 | +0.005 | 1.000 |
| Factual consistency | 0.994 | 0.987 | -0.007 | -0.740 | -0.013 | -0.002 | 0.197 |
| Fact coverage | 0.556 | 0.600 | +0.044 | 7.914 | -0.002 | +0.093 | 0.444 |
| Redundancy | 0.149 | 0.153 | +0.004 | 2.979 | -0.039 | +0.049 | 1.000 |

### Newsroom

| Metric | Before RL | After RL | Difference | Relative change (%) | 95% CI low | 95% CI high | Adjusted p-value |
|---|---:|---:|---:|---:|---:|---:|---:|
| ROUGE-1 F1 | 0.250 | 0.247 | -0.002 | -0.971 | -0.024 | +0.018 | 1.000 |
| ROUGE-2 F1 | 0.153 | 0.149 | -0.004 | -2.759 | -0.028 | +0.018 | 1.000 |
| ROUGE-L F1 | 0.216 | 0.215 | -0.001 | -0.532 | -0.024 | +0.020 | 1.000 |
| BERTScore F1 | 0.768 | 0.765 | -0.003 | -0.371 | -0.011 | +0.005 | 1.000 |
| Factual consistency | 0.989 | 0.991 | +0.002 | 0.156 | -0.005 | +0.009 | 1.000 |
| Fact coverage | 0.565 | 0.570 | +0.005 | 0.863 | -0.044 | +0.054 | 1.000 |
| Redundancy | 0.139 | 0.154 | +0.016 | 11.183 | -0.027 | +0.060 | 1.000 |

### IndoSum

| Metric | Before RL | After RL | Difference | Relative change (%) | 95% CI low | 95% CI high | Adjusted p-value |
|---|---:|---:|---:|---:|---:|---:|---:|
| ROUGE-1 F1 | 0.168 | 0.159 | -0.009 | -5.107 | -0.028 | +0.011 | 1.000 |
| ROUGE-2 F1 | 0.085 | 0.082 | -0.004 | -4.400 | -0.018 | +0.010 | 1.000 |
| ROUGE-L F1 | 0.154 | 0.147 | -0.007 | -4.568 | -0.024 | +0.010 | 1.000 |
| BERTScore F1 | 0.650 | 0.647 | -0.003 | -0.473 | -0.015 | +0.009 | 1.000 |
| Factual consistency | 0.921 | 0.874 | -0.047 | -5.140 | -0.080 | -0.018 | 0.035 |
| Fact coverage | 0.393 | 0.416 | +0.022 | 5.612 | -0.024 | +0.067 | 1.000 |
| Redundancy | 0.422 | 0.431 | +0.009 | 2.127 | -0.046 | +0.063 | 1.000 |

## Table 3. Efficiency

| Model | Parameters | Trained here | Training time | Peak GPU memory | Inference time (s/example) | Measured on |
|---|---|---|---|---|---|---|
| PEGASUS | 571 M | nothing | none | Not Run | 1.01 | Kaggle T4 GPU |
| BART | 406 M | nothing | none | Not Run | 0.28 | Kaggle T4 GPU |
| T5 | 248 M | nothing | none | Not Run | 0.61 | Kaggle T4 GPU |
| PRIMERA | 447 M | nothing | none | Not Run | 0.96 | Kaggle T4 GPU |
| LED | 162 M | nothing | none | Not Run | 0.28 | Kaggle T4 GPU |
| BigBird-Pegasus | 577 M | nothing | none | Not Run | 1.17 | Kaggle T4 GPU |
| CoheraText | 265 M | 17.2 M | 110 min (laptop CPU) | Not Run | Not Run | - |
| SAGE-MDS RL (proposed) | 251 M | 2.7 M | 48 min (20 supervised + 21 candidates + 7 RL) | not used (CPU) | 6.4 | laptop CPU |

Speeds measured on different hardware cannot be compared with each other. The speed of SAGE-MDS RL (encoding and decoding of the 200
NewsSumm examples) was measured on a laptop that was also in use. The same network before RL needed 3.4 s per example.

## Table 4. Ablation study (120 NewsSumm test clusters, greedy decoding)

| Experiment | ROUGE-L F1 | BERTScore F1 | Factual consistency | Coverage | Redundancy | Difference in ROUGE-L from A0 | Adjusted p-value |
|---|---:|---:|---:|---:|---:|---|---|
| A0 Full SAGE-MDS RL | 0.376 | 0.844 | 0.991 | 0.475 | 0.163 |  |  |
| A1 Without RL (supervised only) | 0.364 | 0.841 | 0.987 | 0.455 | 0.167 | -0.012 | 0.411 |
| A2 Without salience selection (lead sentences) | 0.365 | 0.842 | 0.981 | 0.431 | 0.173 | -0.012 | 0.438 |
| A3 Without cross-document aggregation | 0.284 | 0.816 | 0.974 | 0.260 | 0.019 | -0.092 | 0.001 |
| A4 Without factual-support reward | 0.379 | 0.846 | 0.992 | 0.483 | 0.153 | +0.003 | 0.448 |
| A5 Without coverage reward | 0.374 | 0.844 | 0.989 | 0.475 | 0.172 | -0.002 | 0.860 |
| A6 Without redundancy penalty | 0.376 | 0.844 | 0.992 | 0.473 | 0.163 | -0.000 | 0.646 |
| A7 Without KL anchor | 0.288 | 0.811 | 0.827 | 0.394 | 0.260 | -0.088 | 0.001 |

Sentence repair ("self-healing") was tested separately on the same clusters with 2 beams: 8 of 120 summaries had an
unsupported name or number. Factual consistency went from 0.994 to 0.999 and ROUGE-L from
0.393 to 0.393.

## Table 5. Generalization by dataset

| Model | Dataset | Task | Test examples | ROUGE-L F1 | BERTScore F1 | Factual consistency |
|---|---|---|---:|---:|---:|---:|
| SAGE-MDS RL (proposed) | NewsSumm | multi-document (automatic clusters) | 200 | 0.384 | 0.848 | 0.986 |
| SAGE-MDS RL (proposed) | CNN/DailyMail | single-document | 100 | 0.268 | 0.811 | 0.987 |
| SAGE-MDS RL (proposed) | Newsroom | single-document | 100 | 0.215 | 0.765 | 0.991 |
| SAGE-MDS RL (proposed) | IndoSum | single-document | 100 | 0.147 | 0.647 | 0.874 |
| CoheraText | NewsSumm | multi-document (automatic clusters) | 200 | 0.391 | 0.853 | 0.989 |
| CoheraText | CNN/DailyMail | single-document | 100 | 0.284 | 0.824 | 0.997 |
| CoheraText | Newsroom | single-document | 100 | 0.233 | 0.779 | 0.986 |
| CoheraText | IndoSum | single-document | 100 | 0.261 | 0.703 | 0.944 |

## Table 6. Statistical significance

One table per dataset: [NewsSumm](newssumm/README.md), [CNN/DailyMail](cnn_dailymail/README.md), [Newsroom](newsroom/README.md),
[IndoSum](indosum/README.md).

## Table 7. Human evaluation and error analysis

Human ratings: **Not Run**. No person has rated the summaries. Automatic counts on NewsSumm:

| Model | Summaries | With an unsupported name or number | With an unsupported number | With a repeated sentence |
|---|---:|---:|---:|---:|
| PEGASUS | 200 | 189 | 82 | 2 |
| BART | 200 | 15 | 1 | 0 |
| T5 | 200 | 9 | 1 | 1 |
| PRIMERA | 200 | 184 | 49 | 0 |
| LED | 200 | 57 | 5 | 11 |
| BigBird-Pegasus | 200 | 63 | 63 | 13 |
| CoheraText | 200 | 22 | 1 | 12 |
| SAGE-MDS RL (proposed) | 200 | 30 | 2 | 29 |

Contradictions, omissions and coherence need human reading and were not counted.

## Table 8. Reproducibility

| Item | Entry |
|---|---|
| Dataset | NewsSumm (https://zenodo.org/records/17670865), clustered by `sage_mds/cluster_builder.py`; CNN/DailyMail, Newsroom and IndoSum test sets |
| Split | 80/10/10 by cluster, seed 42; ids in `data/splits/` |
| SAGE-MDS RL training | 60 supervised steps (480 clusters), then 40 RL updates (80 clusters), laptop CPU |
| RL algorithm | REINFORCE with a KL anchor; this is not PPO |
| CoheraText training | 1,000 NewsSumm clusters, one pass, laptop CPU |
| The six baselines | published checkpoints, not fine-tuned on NewsSumm |
| Seeds | one (42) |
| Decoding | 2 beams, at most 128 new tokens, for every model |
| Predictions and logs | `outputs/<dataset>/predictions/`, `logs/` |
| Not done | full-data training, fine-tuning of the baselines, three seeds, human evaluation, peak GPU memory |
