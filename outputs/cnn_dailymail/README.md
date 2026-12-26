# CNN/DailyMail: eight models

Scores are on a 0-1 scale. Every model is scored on the same 100 random test examples (seed 42) with the same code
(`sage_mds/evaluate.py`). **Factual consistency is an automatic proxy**: the share of names and numbers in the summaries that occur
in the source articles. It cannot find a wrong relation between correct names, and copying the source raises it.

This dataset has one article per example. It tests how the models generalise, not multi-document summarization.

## Table 1. Main comparison: five evaluation parameters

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

Controls:

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 | Factual consistency |
|---|---:|---:|---:|---:|---:|
| SAGE before RL (supervised only) | 0.387 | 0.181 | 0.275 | 0.813 | 0.994 |

## Further metrics

| Model | ROUGE-Lsum F1 | BERTScore P | BERTScore R | Fact coverage | Redundancy | Distinct-1 | Distinct-2 | Novel bigrams | Copy rate | Words | Compression |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PEGASUS | 0.308 | 0.762 | 0.827 | 0.594 | 0.016 | 0.705 | 0.949 | 0.481 | 0.275 | 98.580 | 6.787 |
| BART | 0.419 | 0.821 | 0.845 | 0.591 | 0.000 | 0.818 | 0.988 | 0.129 | 0.690 | 60.650 | 11.318 |
| T5 | 0.374 | 0.825 | 0.820 | 0.524 | 0.029 | 0.807 | 0.951 | 0.105 | 0.697 | 50.120 | 16.911 |
| PRIMERA | 0.313 | 0.768 | 0.829 | 0.587 | 0.003 | 0.729 | 0.968 | 0.426 | 0.320 | 96.160 | 6.940 |
| LED | 0.349 | 0.784 | 0.847 | 0.689 | 0.038 | 0.697 | 0.927 | 0.004 | 0.990 | 101.800 | 6.645 |
| BigBird-Pegasus | 0.124 | 0.655 | 0.675 | 0.005 | 0.313 | 0.492 | 0.637 | 0.830 | 0.022 | 79.030 | 11.890 |
| CoheraText | 0.387 | 0.806 | 0.844 | 0.636 | 0.048 | 0.739 | 0.925 | 0.080 | 0.784 | 75.140 | 9.481 |
| SAGE-MDS RL (proposed) | 0.348 | 0.800 | 0.824 | 0.600 | 0.153 | 0.653 | 0.815 | 0.155 | 0.619 | 69.900 | 10.372 |

Fact coverage is the share of names and numbers of the human summaries that the summary mentions. Redundancy is the share of
repeated three-word phrases.

## Table 2. SAGE-MDS RL before and after reinforcement learning

| Metric | Before RL | After RL | Difference | Relative change (%) | 95% CI low | 95% CI high | Adjusted p-value |
|---|---:|---:|---:|---:|---:|---:|---:|
| ROUGE-1 F1 | 0.387 | 0.383 | -0.004 | -0.985 | -0.022 | +0.015 | 1.000 |
| ROUGE-2 F1 | 0.181 | 0.173 | -0.008 | -4.272 | -0.023 | +0.008 | 1.000 |
| ROUGE-L F1 | 0.275 | 0.268 | -0.008 | -2.759 | -0.023 | +0.008 | 1.000 |
| BERTScore F1 | 0.813 | 0.811 | -0.002 | -0.223 | -0.008 | +0.005 | 1.000 |
| Factual consistency | 0.994 | 0.987 | -0.007 | -0.740 | -0.013 | -0.002 | 0.197 |
| Fact coverage | 0.556 | 0.600 | +0.044 | 7.914 | -0.002 | +0.093 | 0.444 |
| Redundancy | 0.149 | 0.153 | +0.004 | 2.979 | -0.039 | +0.049 | 1.000 |

## Table 6. Statistical significance

Paired bootstrap 95% intervals and sign-flip tests on the same examples, with Holm's correction for the seven comparisons per metric.

| Comparison | Metric | Score | Baseline score | Difference | 95% CI low | 95% CI high | Adjusted p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| SAGE-MDS RL (proposed) vs PEGASUS | ROUGE-L F1 | 0.268 | 0.203 | +0.065 | +0.047 | +0.083 | 0.001 |
| SAGE-MDS RL (proposed) vs BART | ROUGE-L F1 | 0.268 | 0.316 | -0.048 | -0.072 | -0.025 | 0.001 |
| SAGE-MDS RL (proposed) vs T5 | ROUGE-L F1 | 0.268 | 0.292 | -0.025 | -0.047 | -0.003 | 0.095 |
| SAGE-MDS RL (proposed) vs PRIMERA | ROUGE-L F1 | 0.268 | 0.206 | +0.062 | +0.044 | +0.080 | 0.001 |
| SAGE-MDS RL (proposed) vs LED | ROUGE-L F1 | 0.268 | 0.246 | +0.022 | +0.003 | +0.040 | 0.095 |
| SAGE-MDS RL (proposed) vs BigBird-Pegasus | ROUGE-L F1 | 0.268 | 0.103 | +0.165 | +0.145 | +0.184 | 0.001 |
| SAGE-MDS RL (proposed) vs CoheraText | ROUGE-L F1 | 0.268 | 0.284 | -0.016 | -0.036 | +0.003 | 0.103 |
| SAGE-MDS RL (proposed) vs PEGASUS | BERTScore F1 | 0.811 | 0.793 | +0.018 | +0.010 | +0.027 | 0.001 |
| SAGE-MDS RL (proposed) vs BART | BERTScore F1 | 0.811 | 0.833 | -0.022 | -0.030 | -0.013 | 0.001 |
| SAGE-MDS RL (proposed) vs T5 | BERTScore F1 | 0.811 | 0.822 | -0.011 | -0.019 | -0.002 | 0.044 |
| SAGE-MDS RL (proposed) vs PRIMERA | BERTScore F1 | 0.811 | 0.797 | +0.014 | +0.006 | +0.022 | 0.005 |
| SAGE-MDS RL (proposed) vs LED | BERTScore F1 | 0.811 | 0.814 | -0.003 | -0.011 | +0.005 | 0.511 |
| SAGE-MDS RL (proposed) vs BigBird-Pegasus | BERTScore F1 | 0.811 | 0.664 | +0.147 | +0.134 | +0.159 | 0.001 |
| SAGE-MDS RL (proposed) vs CoheraText | BERTScore F1 | 0.811 | 0.824 | -0.013 | -0.020 | -0.006 | 0.004 |
| SAGE-MDS RL (proposed) vs PEGASUS | Factual consistency | 0.987 | 0.786 | +0.201 | +0.170 | +0.235 | 0.001 |
| SAGE-MDS RL (proposed) vs BART | Factual consistency | 0.987 | 0.988 | -0.001 | -0.011 | +0.010 | 0.835 |
| SAGE-MDS RL (proposed) vs T5 | Factual consistency | 0.987 | 0.997 | -0.010 | -0.017 | -0.005 | 0.010 |
| SAGE-MDS RL (proposed) vs PRIMERA | Factual consistency | 0.987 | 0.791 | +0.196 | +0.173 | +0.222 | 0.001 |
| SAGE-MDS RL (proposed) vs LED | Factual consistency | 0.987 | 0.998 | -0.011 | -0.019 | -0.004 | 0.010 |
| SAGE-MDS RL (proposed) vs BigBird-Pegasus | Factual consistency | 0.987 | 0.252 | +0.735 | +0.637 | +0.820 | 0.001 |
| SAGE-MDS RL (proposed) vs CoheraText | Factual consistency | 0.987 | 0.997 | -0.010 | -0.017 | -0.003 | 0.011 |

| Comparison | Metric | Score | Baseline score | Difference | 95% CI low | 95% CI high | Adjusted p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| CoheraText vs PEGASUS | ROUGE-L F1 | 0.284 | 0.203 | +0.081 | +0.061 | +0.101 | 0.001 |
| CoheraText vs BART | ROUGE-L F1 | 0.284 | 0.316 | -0.032 | -0.053 | -0.012 | 0.007 |
| CoheraText vs T5 | ROUGE-L F1 | 0.284 | 0.292 | -0.008 | -0.029 | +0.013 | 0.440 |
| CoheraText vs PRIMERA | ROUGE-L F1 | 0.284 | 0.206 | +0.078 | +0.060 | +0.098 | 0.001 |
| CoheraText vs LED | ROUGE-L F1 | 0.284 | 0.246 | +0.038 | +0.020 | +0.056 | 0.001 |
| CoheraText vs BigBird-Pegasus | ROUGE-L F1 | 0.284 | 0.103 | +0.181 | +0.160 | +0.202 | 0.001 |
| CoheraText vs SAGE-MDS RL (proposed) | ROUGE-L F1 | 0.284 | 0.268 | +0.016 | -0.003 | +0.036 | 0.206 |
| CoheraText vs PEGASUS | BERTScore F1 | 0.824 | 0.793 | +0.031 | +0.024 | +0.039 | 0.001 |
| CoheraText vs BART | BERTScore F1 | 0.824 | 0.833 | -0.009 | -0.016 | -0.002 | 0.028 |
| CoheraText vs T5 | BERTScore F1 | 0.824 | 0.822 | +0.002 | -0.005 | +0.010 | 0.527 |
| CoheraText vs PRIMERA | BERTScore F1 | 0.824 | 0.797 | +0.027 | +0.020 | +0.034 | 0.001 |
| CoheraText vs LED | BERTScore F1 | 0.824 | 0.814 | +0.010 | +0.003 | +0.017 | 0.028 |
| CoheraText vs BigBird-Pegasus | BERTScore F1 | 0.824 | 0.664 | +0.160 | +0.149 | +0.171 | 0.001 |
| CoheraText vs SAGE-MDS RL (proposed) | BERTScore F1 | 0.824 | 0.811 | +0.013 | +0.006 | +0.020 | 0.004 |
| CoheraText vs PEGASUS | Factual consistency | 0.997 | 0.786 | +0.210 | +0.181 | +0.244 | 0.001 |
| CoheraText vs BART | Factual consistency | 0.997 | 0.988 | +0.009 | -0.000 | +0.019 | 0.169 |
| CoheraText vs T5 | Factual consistency | 0.997 | 0.997 | -0.001 | -0.006 | +0.005 | 1.000 |
| CoheraText vs PRIMERA | Factual consistency | 0.997 | 0.791 | +0.206 | +0.183 | +0.231 | 0.001 |
| CoheraText vs LED | Factual consistency | 0.997 | 0.998 | -0.001 | -0.006 | +0.003 | 0.767 |
| CoheraText vs BigBird-Pegasus | Factual consistency | 0.997 | 0.252 | +0.745 | +0.646 | +0.830 | 0.001 |
| CoheraText vs SAGE-MDS RL (proposed) | Factual consistency | 0.997 | 0.987 | +0.010 | +0.003 | +0.017 | 0.022 |

## Files

- `predictions/`: the summaries of each model
- `metrics/`: all scores of each model for every example
- `table*.csv`: the tables on this page
