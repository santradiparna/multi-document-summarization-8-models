# Multi-document news summarisation: eight models compared

Seven models from our project, plus **CoheraText**, the model proposed in:

> M. Motghare, M. Agarwal, A. Agrawal, "Summarizing India's News: IndoSumm and CoheraText for Multi-Document
> Abstractive Summarization", *IETE Technical Review*, 2026. https://doi.org/10.1080/02564602.2026.2703143

CoheraText here is **our own re-implementation from the paper's equations**. We found no published trained weights.
It differs from the paper in several ways, [listed below](#coheratext-differences-from-the-paper).

## Results on the full test sets

All eight models are scored on every test example of NewsSumm, CNN/DailyMail and IndoSum. Scores are F1 × 100. Reward is the
project's combined score × 100. R-1, R-2 and R-L are ROUGE-1, ROUGE-2 and ROUGE-L. The best score is in bold.

**NewsSumm** (multi-document, 2,294 examples)

| Model | R-1 | R-2 | R-L | BERTScore | Reward |
|---|---:|---:|---:|---:|---:|
| **CoheraText** | **50.7** | **29.6** | **38.4** | **85.2** | **42.7** |
| BART | 47.0 | 27.1 | 35.6 | 84.5 | 39.8 |
| LED | 47.2 | 26.3 | 34.2 | 82.9 | 39.3 |
| PRIMERA | 42.3 | 16.2 | 25.2 | 80.9 | 36.2 |
| PEGASUS | 39.5 | 13.4 | 23.0 | 79.8 | 34.2 |
| T5 | 37.1 | 22.0 | 29.2 | 81.8 | 32.8 |
| SAGE-MDS RL (our proposed model) | 32.4 | 18.9 | 26.1 | 81.4 | 30.7 |
| BigBird-Pegasus | 21.9 | 3.3 | 15.3 | 68.9 | 22.3 |

**CNN/DailyMail** (one article per summary, 11,490 examples)

| Model | R-1 | R-2 | R-L | BERTScore | Reward |
|---|---:|---:|---:|---:|---:|
| BART | **44.5** | **21.3** | **30.9** | **83.0** | **39.3** |
| **CoheraText** | 39.1 | 17.5 | 26.9 | 81.3 | 35.1 |
| SAGE-MDS RL (our proposed model) | 39.0 | 17.8 | 27.8 | 81.3 | 34.9 |
| T5 | 39.0 | 17.8 | 27.8 | 81.3 | 34.9 |
| PRIMERA | 34.7 | 12.4 | 20.8 | 79.6 | 33.3 |
| PEGASUS | 33.3 | 11.3 | 19.7 | 79.0 | 32.4 |
| LED | 36.3 | 15.8 | 22.9 | 80.3 | 32.2 |
| BigBird-Pegasus | 14.0 | 1.6 | 10.4 | 67.1 | 18.4 |

**IndoSum** (Indonesian, one article per summary, 18,774 examples)

| Model | R-1 | R-2 | R-L | BERTScore | Reward |
|---|---:|---:|---:|---:|---:|
| LED | **59.4** | **52.2** | **56.3** | **81.4** | **55.5** |
| BART | 50.1 | 41.3 | 46.7 | 80.0 | 47.3 |
| SAGE-MDS RL (our proposed model) | 37.1 | 28.3 | 34.9 | 72.7 | 37.2 |
| T5 | 37.1 | 28.3 | 34.9 | 72.7 | 37.2 |
| **CoheraText** | 33.1 | 22.1 | 30.9 | 72.0 | 34.5 |
| PRIMERA | 4.9 | 1.4 | 4.0 | 63.2 | 12.9 |
| PEGASUS | 4.2 | 1.0 | 3.5 | 62.4 | 12.3 |
| BigBird-Pegasus | 0.4 | 0.0 | 0.4 | 55.3 | 8.5 |

SAGE-MDS RL selects articles and then uses T5. With one article there is nothing to select, so on CNN/DailyMail and IndoSum
its scores equal T5's. In a sample of 200 NewsSumm clusters its selector kept about one article per cluster (202 of 477
articles), so T5 sees less of the story.

### CoheraText against SAGE-MDS RL

Difference in points, with a paired bootstrap 95% interval:

| Dataset | Metric | Difference | 95% interval | CoheraText is |
|---|---|---:|---:|---|
| NewsSumm | ROUGE-L | +12.3 | +11.7 to +12.9 | higher |
| NewsSumm | Reward | +12.0 | +11.5 to +12.5 | higher |
| CNN/DailyMail | ROUGE-L | −0.9 | −1.1 to −0.7 | lower |
| CNN/DailyMail | Reward | +0.2 | +0.0 to +0.3 | higher |
| IndoSum | ROUGE-L | −4.1 | −4.3 to −3.8 | lower |
| IndoSum | Reward | −2.6 | −2.9 to −2.4 | lower |

On CNN/DailyMail the two models are close: SAGE-MDS RL is slightly ahead on ROUGE-L, and the Reward difference is close to zero.

### Newsroom

The seven models were scored on 5,000 of the 108,633 Newsroom test examples, so there is no full test to compare with.
On a random sample of 100 examples (ROUGE-L / Reward): SAGE-MDS RL and T5 **29.3 / 33.4**, CoheraText 23.3 / 30.6, LED 20.3 / 28.5,
BART 20.0 / 27.8, PEGASUS 13.9 / 25.6, PRIMERA 13.9 / 25.4, BigBird-Pegasus 7.3 / 16.1.

### Does the CoheraText architecture help, or the training?

CoheraText was trained on NewsSumm, and the writers of the other seven models were not. To separate the two effects we
trained a control: the same Flan-T5-base with the same training and none of the CoheraText modules.

| NewsSumm, 200 examples | R-1 | R-2 | R-L | BERTScore | Reward |
|---|---:|---:|---:|---:|---:|
| CoheraText | 51.2 | 30.6 | 39.1 | 85.3 | 43.4 |
| T5 fine-tuned (control) | 50.8 | 30.1 | 38.9 | 85.2 | 43.0 |
| T5, no training | 37.2 | 22.4 | 29.4 | 82.1 | 33.0 |

**There is no clear difference between CoheraText and the control** (ROUGE-L +0.2, 95% interval −0.7 to +1.1).
In this setup, nearly all of CoheraText's lead on NewsSumm comes from the training on NewsSumm and not from its
architecture. This holds for our small re-implementation; it does not show that the paper's full model has no benefit.
The control was tested on these 200 NewsSumm examples only, not on the full test sets.

### Files

- `results/full_test/`: scores of all eight models on every example of the three full test sets, the comparison tables, and the
  CoheraText summaries
- `results/results_table.tex`: all tables in LaTeX. `results/comparison_report.tex`: a short report
- `results/comparison_8_models.csv`, `results/coheratext_vs_each_model.csv`, `results/per_example/`: the earlier test on random
  samples of 100 to 200 examples, which includes the control and Newsroom
- `outputs/predictions/`: the generated summaries of those samples

## Limits of this comparison

- The control (200 NewsSumm examples) and Newsroom (100 examples) use random samples (seed 42), not full test sets.
- CoheraText had training on NewsSumm and the other writers did not. The control above shows how much this matters.
- NewsSumm articles were grouped into clusters automatically, so some reference summaries do not match their articles.
- Four of the 2,294 NewsSumm test summaries share more than 20% of their 8-word phrases with the training data. Training
  clusters that contain a complete article or summary from the test set were removed.
- IndoSum BERTScore uses a multilingual model and cannot be compared with the other datasets.
- These scores cannot be compared with the paper's. The paper tests on IndoSumm (Indian news in English), which is a
  different dataset from IndoSum (Indonesian) used here.

## Models

| File | Model | Weights |
|---|---|---|
| `models/coheratext.py` | CoheraText | trained here, on top of `google/flan-t5-base` |
| `models/sage_mds_rl.py` | SAGE-MDS RL (our proposed model) | selector trained by us, writer `google/flan-t5-base` |
| `models/bart.py` | BART | `facebook/bart-large-cnn` |
| `models/t5.py` | T5 | `google/flan-t5-base` |
| `models/pegasus.py` | PEGASUS | `google/pegasus-multi_news` |
| `models/primera.py` | PRIMERA | `allenai/PRIMERA-multinews` |
| `models/led.py` | LED | `allenai/led-base-16384` |
| `models/bigbird_pegasus.py` | BigBird-Pegasus | `google/bigbird-pegasus-large-arxiv` |

`core/` holds what they share: data loading, the generation loop and the metrics. The seven models' summaries were
produced earlier in our project's evaluation; the files here use the same settings.

We ran each file again on two NewsSumm examples. Six models gave exactly the earlier summaries. BigBird-Pegasus did not:
its output changes with the padding of a batch, and the earlier run used larger batches. With the input padded to 1,088
tokens it gave the earlier summaries again.

## CoheraText: differences from the paper

| Part | Paper | Here |
|---|---|---|
| Backbone | PEGASUS tokenizer | Flan-T5-base and its tokenizer, the same writer as SAGE-MDS RL |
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

The fusion gate stayed near its starting value of 0.98 during training, so the memory had little influence on the output.

## Run it

```
pip install -r requirements.txt

python models/coheratext.py train --steps 1000
python models/coheratext.py generate --dataset newssumm --limit 200
python models/bart.py --dataset newssumm --limit 200        # the other model files work the same way

python evaluate.py score --dataset newssumm --limit 200
python evaluate.py table
python make_latex.py
```

The control uses the same commands with `--plain`. Use `--limit 100` for the other three datasets.

For the full test sets, use `--limit 0` when generating and scoring, then build the comparison from the score files:

```
python full_test.py collect <folder with the seven models' scores> <folder with CoheraText's scores>
python full_test.py table
python make_latex.py
```

The full CoheraText test ran on Kaggle (two T4 GPUs).

The datasets are not included because they have their own licences. Put `<dataset>_test.jsonl.gz` and
`newssumm_train.jsonl.gz` in `data/`, or set `MDS_DATA` to their folder. Each line is one JSON object:

```
{"id": "...", "articles": ["...", "..."], "references": ["..."]}
```

Dataset names: `newssumm`, `cnn_dailymail`, `indosum`, `newsroom`. The CoheraText weights are not in the repository
either; the training command creates them.
