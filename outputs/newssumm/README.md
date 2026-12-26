# NewsSumm: eight models

Scores are on a 0-1 scale. Every model is scored on the same 200 random test examples (seed 42) with the same code
(`sage_mds/evaluate.py`). **Factual consistency is an automatic proxy**: the share of names and numbers in the summaries that occur
in the source articles. It cannot find a wrong relation between correct names, and copying the source raises it.

NewsSumm has no event ids. Articles were grouped automatically, so these are exploratory multi-document results.

## Table 1. Main comparison: five evaluation parameters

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

Controls:

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 | Factual consistency |
|---|---:|---:|---:|---:|---:|
| SAGE before RL (supervised only) | 0.506 | 0.295 | 0.386 | 0.850 | 0.982 |
| T5 trained like CoheraText, without its modules | 0.508 | 0.301 | 0.389 | 0.852 | 0.989 |

## Further metrics

| Model | ROUGE-Lsum F1 | BERTScore P | BERTScore R | Fact coverage | Redundancy | Distinct-1 | Distinct-2 | Novel bigrams | Copy rate | Words | Compression |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PEGASUS | 0.356 | 0.796 | 0.803 | 0.304 | 0.028 | 0.665 | 0.929 | 0.672 | 0.143 | 99.485 | 9.973 |
| BART | 0.428 | 0.867 | 0.823 | 0.358 | 0.002 | 0.810 | 0.980 | 0.054 | 0.855 | 54.005 | 15.590 |
| T5 | 0.339 | 0.861 | 0.786 | 0.281 | 0.006 | 0.867 | 0.978 | 0.053 | 0.886 | 39.230 | 43.747 |
| PRIMERA | 0.385 | 0.806 | 0.816 | 0.337 | 0.004 | 0.677 | 0.956 | 0.590 | 0.202 | 97.480 | 8.455 |
| LED | 0.430 | 0.823 | 0.835 | 0.448 | 0.121 | 0.649 | 0.844 | 0.081 | 0.868 | 89.325 | 12.571 |
| BigBird-Pegasus | 0.192 | 0.681 | 0.682 | 0.010 | 0.356 | 0.405 | 0.578 | 0.866 | 0.010 | 100.230 | 8.539 |
| CoheraText | 0.475 | 0.866 | 0.842 | 0.453 | 0.058 | 0.712 | 0.908 | 0.093 | 0.783 | 74.105 | 13.346 |
| SAGE-MDS RL (proposed) | 0.462 | 0.861 | 0.838 | 0.459 | 0.146 | 0.643 | 0.822 | 0.104 | 0.751 | 77.905 | 12.082 |

Fact coverage is the share of names and numbers of the human summaries that the summary mentions. Redundancy is the share of
repeated three-word phrases.

## Table 2. SAGE-MDS RL before and after reinforcement learning

| Metric | Before RL | After RL | Difference | Relative change (%) | 95% CI low | 95% CI high | Adjusted p-value |
|---|---:|---:|---:|---:|---:|---:|---:|
| ROUGE-1 F1 | 0.506 | 0.501 | -0.005 | -0.937 | -0.015 | +0.006 | 1.000 |
| ROUGE-2 F1 | 0.295 | 0.289 | -0.006 | -2.029 | -0.016 | +0.004 | 1.000 |
| ROUGE-L F1 | 0.386 | 0.384 | -0.002 | -0.470 | -0.011 | +0.008 | 1.000 |
| BERTScore F1 | 0.850 | 0.848 | -0.002 | -0.216 | -0.005 | +0.002 | 1.000 |
| Factual consistency | 0.982 | 0.986 | +0.004 | 0.381 | -0.002 | +0.010 | 1.000 |
| Fact coverage | 0.465 | 0.459 | -0.006 | -1.272 | -0.023 | +0.012 | 1.000 |
| Redundancy | 0.122 | 0.146 | +0.024 | 19.388 | -0.001 | +0.048 | 0.468 |

## Table 6. Statistical significance

Paired bootstrap 95% intervals and sign-flip tests on the same examples, with Holm's correction for the seven comparisons per metric.

| Comparison | Metric | Score | Baseline score | Difference | 95% CI low | 95% CI high | Adjusted p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| SAGE-MDS RL (proposed) vs PEGASUS | ROUGE-L F1 | 0.384 | 0.235 | +0.149 | +0.128 | +0.168 | 0.001 |
| SAGE-MDS RL (proposed) vs BART | ROUGE-L F1 | 0.384 | 0.349 | +0.035 | +0.017 | +0.053 | 0.001 |
| SAGE-MDS RL (proposed) vs T5 | ROUGE-L F1 | 0.384 | 0.294 | +0.090 | +0.067 | +0.113 | 0.001 |
| SAGE-MDS RL (proposed) vs PRIMERA | ROUGE-L F1 | 0.384 | 0.255 | +0.129 | +0.108 | +0.149 | 0.001 |
| SAGE-MDS RL (proposed) vs LED | ROUGE-L F1 | 0.384 | 0.346 | +0.038 | +0.017 | +0.058 | 0.001 |
| SAGE-MDS RL (proposed) vs BigBird-Pegasus | ROUGE-L F1 | 0.384 | 0.152 | +0.232 | +0.210 | +0.252 | 0.001 |
| SAGE-MDS RL (proposed) vs CoheraText | ROUGE-L F1 | 0.384 | 0.391 | -0.007 | -0.023 | +0.009 | 0.424 |
| SAGE-MDS RL (proposed) vs PEGASUS | BERTScore F1 | 0.848 | 0.799 | +0.049 | +0.041 | +0.056 | 0.001 |
| SAGE-MDS RL (proposed) vs BART | BERTScore F1 | 0.848 | 0.844 | +0.004 | -0.001 | +0.010 | 0.240 |
| SAGE-MDS RL (proposed) vs T5 | BERTScore F1 | 0.848 | 0.821 | +0.027 | +0.019 | +0.036 | 0.001 |
| SAGE-MDS RL (proposed) vs PRIMERA | BERTScore F1 | 0.848 | 0.811 | +0.038 | +0.030 | +0.045 | 0.001 |
| SAGE-MDS RL (proposed) vs LED | BERTScore F1 | 0.848 | 0.827 | +0.021 | +0.012 | +0.030 | 0.001 |
| SAGE-MDS RL (proposed) vs BigBird-Pegasus | BERTScore F1 | 0.848 | 0.681 | +0.167 | +0.158 | +0.176 | 0.001 |
| SAGE-MDS RL (proposed) vs CoheraText | BERTScore F1 | 0.848 | 0.853 | -0.005 | -0.011 | +0.001 | 0.240 |
| SAGE-MDS RL (proposed) vs PEGASUS | Factual consistency | 0.986 | 0.677 | +0.310 | +0.278 | +0.343 | 0.001 |
| SAGE-MDS RL (proposed) vs BART | Factual consistency | 0.986 | 0.992 | -0.006 | -0.012 | +0.001 | 0.182 |
| SAGE-MDS RL (proposed) vs T5 | Factual consistency | 0.986 | 0.994 | -0.008 | -0.013 | -0.002 | 0.027 |
| SAGE-MDS RL (proposed) vs PRIMERA | Factual consistency | 0.986 | 0.744 | +0.242 | +0.216 | +0.270 | 0.001 |
| SAGE-MDS RL (proposed) vs LED | Factual consistency | 0.986 | 0.969 | +0.017 | +0.008 | +0.026 | 0.004 |
| SAGE-MDS RL (proposed) vs BigBird-Pegasus | Factual consistency | 0.986 | 0.246 | +0.740 | +0.653 | +0.808 | 0.001 |
| SAGE-MDS RL (proposed) vs CoheraText | Factual consistency | 0.986 | 0.989 | -0.003 | -0.009 | +0.004 | 0.393 |

| Comparison | Metric | Score | Baseline score | Difference | 95% CI low | 95% CI high | Adjusted p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| CoheraText vs PEGASUS | ROUGE-L F1 | 0.391 | 0.235 | +0.156 | +0.136 | +0.175 | 0.001 |
| CoheraText vs BART | ROUGE-L F1 | 0.391 | 0.349 | +0.041 | +0.022 | +0.062 | 0.001 |
| CoheraText vs T5 | ROUGE-L F1 | 0.391 | 0.294 | +0.097 | +0.076 | +0.119 | 0.001 |
| CoheraText vs PRIMERA | ROUGE-L F1 | 0.391 | 0.255 | +0.135 | +0.116 | +0.156 | 0.001 |
| CoheraText vs LED | ROUGE-L F1 | 0.391 | 0.346 | +0.044 | +0.024 | +0.065 | 0.001 |
| CoheraText vs BigBird-Pegasus | ROUGE-L F1 | 0.391 | 0.152 | +0.238 | +0.218 | +0.259 | 0.001 |
| CoheraText vs SAGE-MDS RL (proposed) | ROUGE-L F1 | 0.391 | 0.384 | +0.007 | -0.009 | +0.023 | 0.424 |
| CoheraText vs PEGASUS | BERTScore F1 | 0.853 | 0.799 | +0.054 | +0.047 | +0.061 | 0.001 |
| CoheraText vs BART | BERTScore F1 | 0.853 | 0.844 | +0.009 | +0.003 | +0.016 | 0.009 |
| CoheraText vs T5 | BERTScore F1 | 0.853 | 0.821 | +0.032 | +0.025 | +0.040 | 0.001 |
| CoheraText vs PRIMERA | BERTScore F1 | 0.853 | 0.811 | +0.042 | +0.036 | +0.049 | 0.001 |
| CoheraText vs LED | BERTScore F1 | 0.853 | 0.827 | +0.026 | +0.017 | +0.034 | 0.001 |
| CoheraText vs BigBird-Pegasus | BERTScore F1 | 0.853 | 0.681 | +0.172 | +0.163 | +0.180 | 0.001 |
| CoheraText vs SAGE-MDS RL (proposed) | BERTScore F1 | 0.853 | 0.848 | +0.005 | -0.001 | +0.011 | 0.120 |
| CoheraText vs PEGASUS | Factual consistency | 0.989 | 0.677 | +0.312 | +0.280 | +0.345 | 0.001 |
| CoheraText vs BART | Factual consistency | 0.989 | 0.992 | -0.003 | -0.009 | +0.003 | 0.701 |
| CoheraText vs T5 | Factual consistency | 0.989 | 0.994 | -0.005 | -0.011 | +0.001 | 0.352 |
| CoheraText vs PRIMERA | Factual consistency | 0.989 | 0.744 | +0.245 | +0.219 | +0.273 | 0.001 |
| CoheraText vs LED | Factual consistency | 0.989 | 0.969 | +0.019 | +0.011 | +0.029 | 0.001 |
| CoheraText vs BigBird-Pegasus | Factual consistency | 0.989 | 0.246 | +0.743 | +0.656 | +0.812 | 0.001 |
| CoheraText vs SAGE-MDS RL (proposed) | Factual consistency | 0.989 | 0.986 | +0.003 | -0.004 | +0.009 | 0.701 |

## Files

- `predictions/`: the summaries of each model
- `metrics/`: all scores of each model for every example
- `table*.csv`: the tables on this page
