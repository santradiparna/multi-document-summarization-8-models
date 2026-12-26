# Newsroom: eight models

Scores are on a 0-1 scale. Every model is scored on the same 100 random test examples (seed 42) with the same code
(`sage_mds/evaluate.py`). **Factual consistency is an automatic proxy**: the share of names and numbers in the summaries that occur
in the source articles. It cannot find a wrong relation between correct names, and copying the source raises it.

This dataset has one article per example. It tests how the models generalise, not multi-document summarization.

## Table 1. Main comparison: five evaluation parameters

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

Controls:

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BERTScore F1 | Factual consistency |
|---|---:|---:|---:|---:|---:|
| SAGE before RL (supervised only) | 0.250 | 0.153 | 0.216 | 0.768 | 0.989 |

## Further metrics

| Model | ROUGE-Lsum F1 | BERTScore P | BERTScore R | Fact coverage | Redundancy | Distinct-1 | Distinct-2 | Novel bigrams | Copy rate | Words | Compression |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PEGASUS | 0.168 | 0.712 | 0.803 | 0.569 | 0.023 | 0.696 | 0.938 | 0.501 | 0.285 | 97.630 | 6.096 |
| BART | 0.232 | 0.746 | 0.795 | 0.444 | 0.003 | 0.814 | 0.979 | 0.193 | 0.604 | 50.610 | 12.214 |
| T5 | 0.298 | 0.785 | 0.788 | 0.420 | 0.014 | 0.893 | 0.979 | 0.151 | 0.686 | 28.240 | 46.906 |
| PRIMERA | 0.170 | 0.711 | 0.797 | 0.525 | 0.002 | 0.719 | 0.965 | 0.529 | 0.266 | 93.340 | 6.352 |
| LED | 0.218 | 0.711 | 0.824 | 0.597 | 0.110 | 0.657 | 0.856 | 0.126 | 0.819 | 91.600 | 7.201 |
| BigBird-Pegasus | 0.076 | 0.630 | 0.676 | 0.001 | 0.352 | 0.432 | 0.568 | 0.874 | 0.006 | 87.710 | 8.406 |
| CoheraText | 0.250 | 0.737 | 0.829 | 0.581 | 0.050 | 0.729 | 0.924 | 0.074 | 0.851 | 81.650 | 8.430 |
| SAGE-MDS RL (proposed) | 0.229 | 0.726 | 0.812 | 0.570 | 0.154 | 0.644 | 0.816 | 0.112 | 0.743 | 82.190 | 7.762 |

Fact coverage is the share of names and numbers of the human summaries that the summary mentions. Redundancy is the share of
repeated three-word phrases.

## Table 2. SAGE-MDS RL before and after reinforcement learning

| Metric | Before RL | After RL | Difference | Relative change (%) | 95% CI low | 95% CI high | Adjusted p-value |
|---|---:|---:|---:|---:|---:|---:|---:|
| ROUGE-1 F1 | 0.250 | 0.247 | -0.002 | -0.971 | -0.024 | +0.018 | 1.000 |
| ROUGE-2 F1 | 0.153 | 0.149 | -0.004 | -2.759 | -0.028 | +0.018 | 1.000 |
| ROUGE-L F1 | 0.216 | 0.215 | -0.001 | -0.532 | -0.024 | +0.020 | 1.000 |
| BERTScore F1 | 0.768 | 0.765 | -0.003 | -0.371 | -0.011 | +0.005 | 1.000 |
| Factual consistency | 0.989 | 0.991 | +0.002 | 0.156 | -0.005 | +0.009 | 1.000 |
| Fact coverage | 0.565 | 0.570 | +0.005 | 0.863 | -0.044 | +0.054 | 1.000 |
| Redundancy | 0.139 | 0.154 | +0.016 | 11.183 | -0.027 | +0.060 | 1.000 |

## Table 6. Statistical significance

Paired bootstrap 95% intervals and sign-flip tests on the same examples, with Holm's correction for the seven comparisons per metric.

| Comparison | Metric | Score | Baseline score | Difference | 95% CI low | 95% CI high | Adjusted p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| SAGE-MDS RL (proposed) vs PEGASUS | ROUGE-L F1 | 0.215 | 0.139 | +0.076 | +0.050 | +0.103 | 0.001 |
| SAGE-MDS RL (proposed) vs BART | ROUGE-L F1 | 0.215 | 0.200 | +0.015 | -0.014 | +0.046 | 0.672 |
| SAGE-MDS RL (proposed) vs T5 | ROUGE-L F1 | 0.215 | 0.293 | -0.078 | -0.116 | -0.040 | 0.001 |
| SAGE-MDS RL (proposed) vs PRIMERA | ROUGE-L F1 | 0.215 | 0.139 | +0.076 | +0.045 | +0.106 | 0.001 |
| SAGE-MDS RL (proposed) vs LED | ROUGE-L F1 | 0.215 | 0.203 | +0.012 | -0.013 | +0.037 | 0.672 |
| SAGE-MDS RL (proposed) vs BigBird-Pegasus | ROUGE-L F1 | 0.215 | 0.073 | +0.142 | +0.112 | +0.174 | 0.001 |
| SAGE-MDS RL (proposed) vs CoheraText | ROUGE-L F1 | 0.215 | 0.233 | -0.018 | -0.041 | +0.003 | 0.409 |
| SAGE-MDS RL (proposed) vs PEGASUS | BERTScore F1 | 0.765 | 0.754 | +0.011 | +0.000 | +0.022 | 0.169 |
| SAGE-MDS RL (proposed) vs BART | BERTScore F1 | 0.765 | 0.769 | -0.003 | -0.015 | +0.009 | 1.000 |
| SAGE-MDS RL (proposed) vs T5 | BERTScore F1 | 0.765 | 0.785 | -0.020 | -0.032 | -0.008 | 0.006 |
| SAGE-MDS RL (proposed) vs PRIMERA | BERTScore F1 | 0.765 | 0.751 | +0.014 | +0.002 | +0.027 | 0.120 |
| SAGE-MDS RL (proposed) vs LED | BERTScore F1 | 0.765 | 0.762 | +0.003 | -0.009 | +0.016 | 1.000 |
| SAGE-MDS RL (proposed) vs BigBird-Pegasus | BERTScore F1 | 0.765 | 0.652 | +0.114 | +0.098 | +0.130 | 0.001 |
| SAGE-MDS RL (proposed) vs CoheraText | BERTScore F1 | 0.765 | 0.779 | -0.014 | -0.022 | -0.006 | 0.012 |
| SAGE-MDS RL (proposed) vs PEGASUS | Factual consistency | 0.991 | 0.761 | +0.229 | +0.189 | +0.274 | 0.001 |
| SAGE-MDS RL (proposed) vs BART | Factual consistency | 0.991 | 0.968 | +0.022 | +0.006 | +0.042 | 0.013 |
| SAGE-MDS RL (proposed) vs T5 | Factual consistency | 0.991 | 0.993 | -0.003 | -0.009 | +0.005 | 0.517 |
| SAGE-MDS RL (proposed) vs PRIMERA | Factual consistency | 0.991 | 0.746 | +0.244 | +0.201 | +0.291 | 0.001 |
| SAGE-MDS RL (proposed) vs LED | Factual consistency | 0.991 | 0.951 | +0.040 | +0.024 | +0.057 | 0.001 |
| SAGE-MDS RL (proposed) vs BigBird-Pegasus | Factual consistency | 0.991 | 0.190 | +0.801 | +0.701 | +0.877 | 0.001 |
| SAGE-MDS RL (proposed) vs CoheraText | Factual consistency | 0.991 | 0.986 | +0.005 | -0.003 | +0.014 | 0.517 |

| Comparison | Metric | Score | Baseline score | Difference | 95% CI low | 95% CI high | Adjusted p-value |
|---|---|---:|---:|---:|---:|---:|---:|
| CoheraText vs PEGASUS | ROUGE-L F1 | 0.233 | 0.139 | +0.094 | +0.061 | +0.130 | 0.001 |
| CoheraText vs BART | ROUGE-L F1 | 0.233 | 0.200 | +0.032 | -0.003 | +0.072 | 0.200 |
| CoheraText vs T5 | ROUGE-L F1 | 0.233 | 0.293 | -0.060 | -0.098 | -0.020 | 0.010 |
| CoheraText vs PRIMERA | ROUGE-L F1 | 0.233 | 0.139 | +0.093 | +0.061 | +0.129 | 0.001 |
| CoheraText vs LED | ROUGE-L F1 | 0.233 | 0.203 | +0.030 | +0.001 | +0.061 | 0.175 |
| CoheraText vs BigBird-Pegasus | ROUGE-L F1 | 0.233 | 0.073 | +0.159 | +0.124 | +0.199 | 0.001 |
| CoheraText vs SAGE-MDS RL (proposed) | ROUGE-L F1 | 0.233 | 0.215 | +0.018 | -0.003 | +0.041 | 0.200 |
| CoheraText vs PEGASUS | BERTScore F1 | 0.779 | 0.754 | +0.025 | +0.014 | +0.037 | 0.001 |
| CoheraText vs BART | BERTScore F1 | 0.779 | 0.769 | +0.010 | -0.002 | +0.024 | 0.240 |
| CoheraText vs T5 | BERTScore F1 | 0.779 | 0.785 | -0.006 | -0.018 | +0.007 | 0.332 |
| CoheraText vs PRIMERA | BERTScore F1 | 0.779 | 0.751 | +0.028 | +0.016 | +0.040 | 0.001 |
| CoheraText vs LED | BERTScore F1 | 0.779 | 0.762 | +0.017 | +0.004 | +0.031 | 0.032 |
| CoheraText vs BigBird-Pegasus | BERTScore F1 | 0.779 | 0.652 | +0.128 | +0.111 | +0.144 | 0.001 |
| CoheraText vs SAGE-MDS RL (proposed) | BERTScore F1 | 0.779 | 0.765 | +0.014 | +0.006 | +0.022 | 0.010 |
| CoheraText vs PEGASUS | Factual consistency | 0.986 | 0.761 | +0.224 | +0.182 | +0.269 | 0.001 |
| CoheraText vs BART | Factual consistency | 0.986 | 0.968 | +0.017 | -0.001 | +0.039 | 0.170 |
| CoheraText vs T5 | Factual consistency | 0.986 | 0.993 | -0.008 | -0.017 | +0.002 | 0.302 |
| CoheraText vs PRIMERA | Factual consistency | 0.986 | 0.746 | +0.239 | +0.195 | +0.287 | 0.001 |
| CoheraText vs LED | Factual consistency | 0.986 | 0.951 | +0.035 | +0.016 | +0.054 | 0.001 |
| CoheraText vs BigBird-Pegasus | Factual consistency | 0.986 | 0.190 | +0.796 | +0.696 | +0.873 | 0.001 |
| CoheraText vs SAGE-MDS RL (proposed) | Factual consistency | 0.986 | 0.991 | -0.005 | -0.014 | +0.003 | 0.302 |

## Files

- `predictions/`: the summaries of each model
- `metrics/`: all scores of each model for every example
- `table*.csv`: the tables on this page
