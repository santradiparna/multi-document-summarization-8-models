# IndoSum: eight models

Scores are on a 0-1 scale. Every model is scored on the same 100 random test examples (seed 42) with the same code
(`sage_mds/evaluate.py`). **Factual consistency is an automatic proxy**: the share of names and numbers in the summaries that occur
in the source articles. It cannot find a wrong relation between correct names, and copying the source raises it.

This dataset has one article per example. It tests how the models generalise, not multi-document summarization.

IndoSum is Indonesian, and SAGE-MDS RL and CoheraText were trained on English. BERTScore uses a multilingual model here and cannot be compared with the other datasets.

## Table 1. Main comparison: five evaluation parameters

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

Controls:

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 | Factual consistency |
|---|---:|---:|---:|---:|---:|
| SAGE before RL (supervised only) | 0.168 | 0.085 | 0.154 | 0.650 | 0.921 |

## Further metrics

| Model | ROUGE-Lsum F1 | BERTScore P | BERTScore R | Fact coverage | Redundancy | Distinct-1 | Distinct-2 | Novel bigrams | Copy rate | Words | Compression |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PEGASUS | 0.035 | 0.620 | 0.626 | 0.157 | 0.052 | 0.625 | 0.892 | 0.988 | 0.000 | 97.850 | 3.664 |
| BART | 0.463 | 0.823 | 0.759 | 0.524 | 0.002 | 0.912 | 0.990 | 0.077 | 0.818 | 36.480 | 10.080 |
| T5 | 0.336 | 0.744 | 0.694 | 0.446 | 0.203 | 0.685 | 0.764 | 0.390 | 0.441 | 38.160 | 11.324 |
| PRIMERA | 0.044 | 0.630 | 0.637 | 0.230 | 0.003 | 0.662 | 0.949 | 0.981 | 0.001 | 98.960 | 3.671 |
| LED | 0.541 | 0.806 | 0.788 | 0.633 | 0.037 | 0.829 | 0.935 | 0.030 | 0.940 | 56.500 | 9.199 |
| BigBird-Pegasus | 0.004 | 0.546 | 0.564 | 0.002 | 0.353 | 0.383 | 0.563 | 1.000 | 0.000 | 102.140 | 3.592 |
| CoheraText | 0.275 | 0.717 | 0.691 | 0.550 | 0.221 | 0.605 | 0.736 | 0.622 | 0.201 | 58.850 | 7.299 |
| SAGE-MDS RL (proposed) | 0.151 | 0.659 | 0.637 | 0.416 | 0.431 | 0.420 | 0.524 | 0.789 | 0.075 | 71.180 | 5.924 |

Fact coverage is the share of names and numbers of the human summaries that the summary mentions. Redundancy is the share of
repeated three-word phrases.

## Table 2. SAGE-MDS RL before and after reinforcement learning

| Metric | Before RL | After RL | Difference | Relative change (%) | 95% CI low | 95% CI high | Adjusted p-value |
|---|---:|---:|---:|---:|---:|---:|---:|
| ROUGE-1 F1 | 0.168 | 0.159 | -0.009 | -5.107 | -0.028 | +0.011 | 1.000 |
| ROUGE-2 F1 | 0.085 | 0.082 | -0.004 | -4.400 | -0.018 | +0.010 | 1.000 |
| ROUGE-L F1 | 0.154 | 0.147 | -0.007 | -4.568 | -0.024 | +0.010 | 1.000 |
| BERTScore F1 | 0.650 | 0.647 | -0.003 | -0.473 | -0.015 | +0.009 | 1.000 |
| Factual consistency | 0.921 | 0.874 | -0.047 | -5.140 | -0.080 | -0.018 | 0.035 |
| Fact coverage | 0.393 | 0.416 | +0.022 | 5.612 | -0.024 | +0.067 | 1.000 |
| Redundancy | 0.422 | 0.431 | +0.009 | 2.127 | -0.046 | +0.063 | 1.000 |

## Table 6. Statistical significance

Paired bootstrap 95% intervals and sign-flip tests on the same examples, with Holm's correction for the seven comparisons per metric.

| Comparison | Metric | Score | Baseline score | Difference | 95% CI low | 95% CI high | Adjusted p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| SAGE-MDS RL (proposed) vs PEGASUS | ROUGE-L F1 | 0.147 | 0.032 | +0.115 | +0.092 | +0.138 | 0.001 |
| SAGE-MDS RL (proposed) vs BART | ROUGE-L F1 | 0.147 | 0.441 | -0.294 | -0.331 | -0.258 | 0.001 |
| SAGE-MDS RL (proposed) vs T5 | ROUGE-L F1 | 0.147 | 0.323 | -0.176 | -0.218 | -0.135 | 0.001 |
| SAGE-MDS RL (proposed) vs PRIMERA | ROUGE-L F1 | 0.147 | 0.038 | +0.109 | +0.087 | +0.132 | 0.001 |
| SAGE-MDS RL (proposed) vs LED | ROUGE-L F1 | 0.147 | 0.517 | -0.370 | -0.421 | -0.320 | 0.001 |
| SAGE-MDS RL (proposed) vs BigBird-Pegasus | ROUGE-L F1 | 0.147 | 0.004 | +0.143 | +0.121 | +0.166 | 0.001 |
| SAGE-MDS RL (proposed) vs CoheraText | ROUGE-L F1 | 0.147 | 0.261 | -0.115 | -0.147 | -0.085 | 0.001 |
| SAGE-MDS RL (proposed) vs PEGASUS | BERTScore F1 | 0.647 | 0.623 | +0.024 | +0.011 | +0.038 | 0.002 |
| SAGE-MDS RL (proposed) vs BART | BERTScore F1 | 0.647 | 0.789 | -0.142 | -0.157 | -0.128 | 0.001 |
| SAGE-MDS RL (proposed) vs T5 | BERTScore F1 | 0.647 | 0.718 | -0.071 | -0.090 | -0.051 | 0.001 |
| SAGE-MDS RL (proposed) vs PRIMERA | BERTScore F1 | 0.647 | 0.634 | +0.014 | -0.001 | +0.028 | 0.070 |
| SAGE-MDS RL (proposed) vs LED | BERTScore F1 | 0.647 | 0.797 | -0.150 | -0.168 | -0.131 | 0.001 |
| SAGE-MDS RL (proposed) vs BigBird-Pegasus | BERTScore F1 | 0.647 | 0.554 | +0.093 | +0.077 | +0.109 | 0.001 |
| SAGE-MDS RL (proposed) vs CoheraText | BERTScore F1 | 0.647 | 0.703 | -0.056 | -0.072 | -0.040 | 0.001 |
| SAGE-MDS RL (proposed) vs PEGASUS | Factual consistency | 0.874 | 0.309 | +0.565 | +0.517 | +0.609 | 0.001 |
| SAGE-MDS RL (proposed) vs BART | Factual consistency | 0.874 | 0.991 | -0.118 | -0.157 | -0.081 | 0.001 |
| SAGE-MDS RL (proposed) vs T5 | Factual consistency | 0.874 | 0.985 | -0.112 | -0.150 | -0.076 | 0.001 |
| SAGE-MDS RL (proposed) vs PRIMERA | Factual consistency | 0.874 | 0.349 | +0.525 | +0.471 | +0.579 | 0.001 |
| SAGE-MDS RL (proposed) vs LED | Factual consistency | 0.874 | 0.994 | -0.120 | -0.159 | -0.085 | 0.001 |
| SAGE-MDS RL (proposed) vs BigBird-Pegasus | Factual consistency | 0.874 | 0.117 | +0.756 | +0.694 | +0.806 | 0.001 |
| SAGE-MDS RL (proposed) vs CoheraText | Factual consistency | 0.874 | 0.944 | -0.070 | -0.103 | -0.040 | 0.001 |

| Comparison | Metric | Score | Baseline score | Difference | 95% CI low | 95% CI high | Adjusted p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| CoheraText vs PEGASUS | ROUGE-L F1 | 0.261 | 0.032 | +0.230 | +0.193 | +0.269 | 0.001 |
| CoheraText vs BART | ROUGE-L F1 | 0.261 | 0.441 | -0.180 | -0.220 | -0.139 | 0.001 |
| CoheraText vs T5 | ROUGE-L F1 | 0.261 | 0.323 | -0.061 | -0.103 | -0.020 | 0.004 |
| CoheraText vs PRIMERA | ROUGE-L F1 | 0.261 | 0.038 | +0.223 | +0.186 | +0.265 | 0.001 |
| CoheraText vs LED | ROUGE-L F1 | 0.261 | 0.517 | -0.256 | -0.307 | -0.205 | 0.001 |
| CoheraText vs BigBird-Pegasus | ROUGE-L F1 | 0.261 | 0.004 | +0.257 | +0.220 | +0.297 | 0.001 |
| CoheraText vs SAGE-MDS RL (proposed) | ROUGE-L F1 | 0.261 | 0.147 | +0.115 | +0.085 | +0.147 | 0.001 |
| CoheraText vs PEGASUS | BERTScore F1 | 0.703 | 0.623 | +0.080 | +0.064 | +0.097 | 0.001 |
| CoheraText vs BART | BERTScore F1 | 0.703 | 0.789 | -0.086 | -0.102 | -0.070 | 0.001 |
| CoheraText vs T5 | BERTScore F1 | 0.703 | 0.718 | -0.015 | -0.034 | +0.005 | 0.140 |
| CoheraText vs PRIMERA | BERTScore F1 | 0.703 | 0.634 | +0.070 | +0.053 | +0.088 | 0.001 |
| CoheraText vs LED | BERTScore F1 | 0.703 | 0.797 | -0.094 | -0.113 | -0.074 | 0.001 |
| CoheraText vs BigBird-Pegasus | BERTScore F1 | 0.703 | 0.554 | +0.149 | +0.132 | +0.166 | 0.001 |
| CoheraText vs SAGE-MDS RL (proposed) | BERTScore F1 | 0.703 | 0.647 | +0.056 | +0.040 | +0.072 | 0.001 |
| CoheraText vs PEGASUS | Factual consistency | 0.944 | 0.309 | +0.635 | +0.590 | +0.679 | 0.001 |
| CoheraText vs BART | Factual consistency | 0.944 | 0.991 | -0.047 | -0.072 | -0.023 | 0.001 |
| CoheraText vs T5 | Factual consistency | 0.944 | 0.985 | -0.041 | -0.064 | -0.020 | 0.002 |
| CoheraText vs PRIMERA | Factual consistency | 0.944 | 0.349 | +0.595 | +0.543 | +0.645 | 0.001 |
| CoheraText vs LED | Factual consistency | 0.944 | 0.994 | -0.050 | -0.073 | -0.027 | 0.001 |
| CoheraText vs BigBird-Pegasus | Factual consistency | 0.944 | 0.117 | +0.827 | +0.771 | +0.872 | 0.001 |
| CoheraText vs SAGE-MDS RL (proposed) | Factual consistency | 0.944 | 0.874 | +0.070 | +0.040 | +0.103 | 0.001 |

## Files

- `predictions/`: the summaries of each model
- `metrics/`: all scores of each model for every example
- `table*.csv`: the tables on this page
