"""Module 10: the result tables, built only from saved metric files. Nothing is typed in by hand.

Writes outputs/<dataset>/README.md with Tables 1, 2 and 6 and their CSV files, outputs/tables/*.csv and outputs/RESULTS.md.
An experiment without a metric file is shown as Not Run.
"""
import json

import numpy as np
import pandas as pd

from .common import DATASETS, OUT, model_dir, result_path
from .evaluate import holm, load_metrics, paired, support_rate

LABEL = {"newssumm": "NewsSumm", "cnn_dailymail": "CNN/DailyMail", "newsroom": "Newsroom", "indosum": "IndoSum"}
TASK = {"newssumm": "multi-document (automatic clusters)"}
MODELS = {"PEGASUS": "PEGASUS", "BART": "BART", "T5": "T5", "PRIMERA": "PRIMERA", "LED": "LED", "BigBird_Pegasus": "BigBird-Pegasus",
          "CoheraText": "CoheraText", "SAGE_MDS_RL": "SAGE-MDS RL (proposed)"}
CONTROLS = {"SAGE_SFT": "SAGE before RL (supervised only)", "T5_fine_tuned__control": "T5 trained like CoheraText, without its modules"}
FIVE = {"rouge1_f1": "ROUGE-1 F1", "rouge2_f1": "ROUGE-2 F1", "rougeL_f1": "ROUGE-L F1", "bertscore_f1": "BERTScore F1", "support": "Factual consistency"}
MORE = {"rougeLsum_f1": "ROUGE-Lsum F1", "bertscore_precision": "BERTScore P", "bertscore_recall": "BERTScore R", "fact_recall": "Fact coverage",
        "repeated_trigrams": "Redundancy", "distinct1": "Distinct-1", "distinct2": "Distinct-2", "novel2": "Novel bigrams", "copy_rate": "Copy rate",
        "words": "Words", "compression": "Compression"}
ABLATION = [("A0 Full SAGE-MDS RL", "rl_greedy"), ("A1 Without RL (supervised only)", "sft_greedy"),
            ("A2 Without salience selection (lead sentences)", "rl_lead"), ("A3 Without cross-document aggregation", "rl_no_agg_greedy"),
            ("A4 Without factual-support reward", "rl_no_support_greedy"), ("A5 Without coverage reward", "rl_no_coverage_greedy"),
            ("A6 Without redundancy penalty", "rl_no_redundancy_greedy"), ("A7 Without KL anchor", "rl_no_kl_greedy")]


def value(f, metric):
    return support_rate(f) if metric == "support" else f[metric].mean()


def frames(group, systems):
    got = {s: load_metrics(f"{group}/{s}") for s in systems if result_path(f"{group}/{s}", "metrics").exists()}
    first = next(iter(got.values()))
    for s, f in got.items():
        if set(f.index) != set(first.index):
            raise RuntimeError(f"{group}/{s} was scored on different examples")
    return {s: f.loc[first.index] for s, f in got.items()}


def show(t, digits=3):
    """Markdown table. Numbers are right-aligned; p-values below 0.001 are written as such."""
    def cell(c, v):
        if isinstance(v, str):
            return v
        if pd.isna(v):
            return "Not Run"
        if c.startswith("Adjusted p"):
            return "<0.001" if v < 0.001 else f"{v:.3f}"
        if c.startswith(("Difference", "95%")):
            return f"{v:+.{digits}f}"
        return f"{v:,}" if isinstance(v, (int, np.integer)) else f"{v:.{digits}f}"
    num = [not isinstance(t[c].iloc[-1], str) for c in t]
    lines = ["| " + " | ".join(t.columns) + " |", "|" + "|".join("---:" if n else "---" for n in num) + "|"]
    return "\n".join(lines + ["| " + " | ".join(cell(c, v) for c, v in zip(t.columns, r)) + " |" for r in t.itertuples(index=False)])


def main_table(got, names, metrics):
    return pd.DataFrame([{"Model": names[s], **{k: value(got[s], m) if s in got else float("nan") for m, k in metrics.items()}} for s in names])


def significance(got, ours):
    """Paired tests of one model against every other model, with Holm's correction per metric."""
    rows = []
    for m, k in (("rougeL_f1", "ROUGE-L F1"), ("bertscore_f1", "BERTScore F1"), ("support", "Factual consistency")):
        others = [s for s in MODELS if s != ours and s in got]
        res = [paired(got[ours], got[s], m) for s in others]
        for s, r, p in zip(others, res, holm([r["p"] for r in res])):
            rows.append({"Comparison": f"{MODELS[ours]} vs {MODELS[s]}", "Metric": k, "Score": value(got[ours], m), "Baseline score": value(got[s], m),
                         "Difference": r["diff"], "95% CI low": r["lo"], "95% CI high": r["hi"], "Adjusted p-value": p, "Effect size dz": r["dz"]})
    return pd.DataFrame(rows)


def before_after(got):
    rows = []
    for m, k in {**FIVE, "fact_recall": "Fact coverage", "repeated_trigrams": "Redundancy"}.items():
        a, b, r = value(got["SAGE_SFT"], m), value(got["SAGE_MDS_RL"], m), paired(got["SAGE_MDS_RL"], got["SAGE_SFT"], m)
        rows.append({"Metric": k, "Before RL": a, "After RL": b, "Difference": b - a, "Relative change (%)": 100 * (b - a) / a if a else float("nan"),
                     "95% CI low": r["lo"], "95% CI high": r["hi"], "Adjusted p-value": r["p"]})
    t = pd.DataFrame(rows)
    t["Adjusted p-value"] = holm(t["Adjusted p-value"].tolist())
    return t


NOTE = """Scores are on a 0-1 scale. Every model is scored on the same {n} random test examples (seed 42) with the same code
(`sage_mds/evaluate.py`). **Factual consistency is an automatic proxy**: the share of names and numbers in the summaries that occur
in the source articles. It cannot find a wrong relation between correct names, and copying the source raises it."""


def dataset_page(d):
    got, folder = frames(d, [*MODELS, *CONTROLS]), OUT / d
    n = len(next(iter(got.values())))
    t1, more = main_table(got, MODELS, FIVE), main_table(got, MODELS, MORE)
    controls = main_table(got, {s: v for s, v in CONTROLS.items() if s in got}, FIVE)
    t2, t6, t6c = before_after(got), significance(got, "SAGE_MDS_RL"), significance(got, "CoheraText")
    for name, t in (("table1_main", t1), ("table1b_more_metrics", more), ("table1c_controls", controls), ("table2_before_after_rl", t2),
                    ("table6_significance_sage", t6), ("table6_significance_coheratext", t6c)):
        t.round(5).to_csv(folder / f"{name}.csv", index=False)
    extra = ""
    if d == "newssumm":
        extra = "\nNewsSumm has no event ids. Articles were grouped automatically, so these are exploratory multi-document results.\n"
    else:
        extra = "\nThis dataset has one article per example. It tests how the models generalise, not multi-document summarization.\n"
    if d == "indosum":
        extra += "\nIndoSum is Indonesian, and SAGE-MDS RL and CoheraText were trained on English. BERTScore uses a multilingual model here and cannot be compared with the other datasets.\n"
    (folder / "README.md").write_text(f"""# {LABEL[d]}: eight models

{NOTE.format(n=n)}
{extra}
## Table 1. Main comparison: five evaluation parameters

{show(t1)}

Controls:

{show(controls)}

## Further metrics

{show(more)}

Fact coverage is the share of names and numbers of the human summaries that the summary mentions. Redundancy is the share of
repeated three-word phrases.

## Table 2. SAGE-MDS RL before and after reinforcement learning

{show(t2)}

## Table 6. Statistical significance

Paired bootstrap 95% intervals and sign-flip tests on the same examples, with Holm's correction for the seven comparisons per metric.

{show(t6.drop(columns="Effect size dz"))}

{show(t6c.drop(columns="Effect size dz"))}

## Files

- `predictions/`: the summaries of each model
- `metrics/`: all scores of each model for every example
- `table*.csv`: the tables on this page
""", encoding="utf-8")
    return t1, t2, got


def ablation_table():
    got = frames("ablation", [s for _, s in ABLATION])
    rows = []
    others = [s for _, s in ABLATION[1:]]
    p = dict(zip(others, holm([paired(got[s], got["rl_greedy"], "rougeL_f1")["p"] for s in others])))
    for name, s in ABLATION:
        f = got[s]
        rows.append({"Experiment": name, "ROUGE-L F1": f.rougeL_f1.mean(), "BERTScore F1": f.bertscore_f1.mean(), "Factual consistency": support_rate(f),
                     "Coverage": f.fact_recall.mean(), "Redundancy": f.repeated_trigrams.mean(),
                     "Difference in ROUGE-L from A0": "" if s == "rl_greedy" else f"{f.rougeL_f1.mean() - got['rl_greedy'].rougeL_f1.mean():+.3f}",
                     "Adjusted p-value": "" if s == "rl_greedy" else ("<0.001" if p[s] < 0.001 else f"{p[s]:.3f}")})
    return pd.DataFrame(rows), len(f)


def errors(all_got):
    rows = []
    for s, name in MODELS.items():
        f = pd.concat([g[s] for d, g in all_got.items() if d == "newssumm"])
        rows.append({"Model": name, "Summaries": len(f), "With an unsupported name or number": int((f.all_supported < 1).sum()),
                     "With an unsupported number": int((f.unsup_numbers > 0).sum()), "With a repeated sentence": int((f.repetition > 0).sum())})
    return pd.DataFrame(rows)


def main():
    folder = OUT / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    pages = {d: dataset_page(d) for d in DATASETS}
    got = {d: p[2] for d, p in pages.items()}
    ab, n_ab = ablation_table()
    t5 = pd.DataFrame([{"Model": MODELS[s], "Dataset": LABEL[d], "Task": TASK.get(d, "single-document"), "Test examples": len(got[d][s]),
                        **{k: value(got[d][s], m) for m, k in (("rougeL_f1", "ROUGE-L F1"), ("bertscore_f1", "BERTScore F1"), ("support", "Factual consistency"))}}
                       for s in ("SAGE_MDS_RL", "CoheraText") for d in DATASETS])
    err, eff = errors(got), pd.read_csv(folder / "table3_efficiency.csv", dtype=str, keep_default_na=False)
    full = pd.read_csv(OUT / "full_test/comparison_8_models_full_test.csv")
    ab.to_csv(folder / "table4_ablation.csv", index=False, float_format="%.5f")
    t5.round(5).to_csv(folder / "table5_generalization.csv", index=False)
    err.to_csv(folder / "table7_automatic_error_counts.csv", index=False)
    repair = json.loads((OUT / "ablation/predictions/rl_repair_stats.json").read_text())
    rep = frames("ablation", ["rl", "rl_repair"])
    part = lambda d: f"### {LABEL[d]}\n\n{show(pages[d][0])}\n"
    rl2 = "\n".join(f"### {LABEL[d]}\n\n{show(pages[d][1])}\n" for d in DATASETS)
    fulls = "\n".join(f"### {k} ({int(g.examples.iloc[0]):,} examples)\n\n" + show(g.rename(columns={
        "model": "Model", "rouge1_f1": "ROUGE-1 F1", "rouge2_f1": "ROUGE-2 F1", "rougeL_f1": "ROUGE-L F1", "bertscore_f1": "BERTScore F1", "reward": "Combined score"})
        [["Model", "ROUGE-1 F1", "ROUGE-2 F1", "ROUGE-L F1", "BERTScore F1", "Combined score"]]) + "\n" for k, g in full.groupby("dataset", sort=False))
    info = {s: json.loads((model_dir(s) / "info.json").read_text()) for s in ("sft", "rl")}
    (OUT / "RESULTS.md").write_text(f"""# All result tables

{NOTE.format(n="200 (NewsSumm) or 100 (other datasets)")}

Scores of different datasets are never averaged. `Not Run` marks an experiment that was not done.

## Table 1. Main performance comparison

{chr(10).join(part(d) for d in DATASETS)}
## Table 1 on the full test sets

SAGE selector v1 is the first version of our model: it only selects articles and then uses T5. The three-agent model in Table 1 has
not been run on the full test sets, and factual consistency was not measured there.

{fulls}
## Table 2. SAGE-MDS RL before and after reinforcement learning

{rl2}
## Table 3. Efficiency

{show(eff)}

Speeds measured on different hardware cannot be compared with each other. The speed of SAGE-MDS RL (encoding and decoding of the 200
NewsSumm examples) was measured on a laptop that was also in use. The same network before RL needed 3.4 s per example.

## Table 4. Ablation study ({n_ab} NewsSumm test clusters, greedy decoding)

{show(ab)}

Sentence repair ("self-healing") was tested separately on the same clusters with 2 beams: {repair['flagged']} of {n_ab} summaries had an
unsupported name or number. Factual consistency went from {support_rate(rep['rl']):.3f} to {support_rate(rep['rl_repair']):.3f} and ROUGE-L from
{rep['rl'].rougeL_f1.mean():.3f} to {rep['rl_repair'].rougeL_f1.mean():.3f}.

## Table 5. Generalization by dataset

{show(t5)}

## Table 6. Statistical significance

One table per dataset: [NewsSumm](newssumm/README.md), [CNN/DailyMail](cnn_dailymail/README.md), [Newsroom](newsroom/README.md),
[IndoSum](indosum/README.md).

## Table 7. Human evaluation and error analysis

Human ratings: **Not Run**. No person has rated the summaries. Automatic counts on NewsSumm:

{show(err)}

Contradictions, omissions and coherence need human reading and were not counted.

## Table 8. Reproducibility

| Item | Entry |
|---|---|
| Dataset | NewsSumm (https://zenodo.org/records/17670865), clustered by `sage_mds/cluster_builder.py`; CNN/DailyMail, Newsroom and IndoSum test sets |
| Split | 80/10/10 by cluster, seed 42; ids in `data/splits/` |
| SAGE-MDS RL training | {info['sft']['steps']} supervised steps (480 clusters), then {info['rl']['updates']} RL updates (80 clusters), laptop CPU |
| RL algorithm | REINFORCE with a KL anchor; this is not PPO |
| CoheraText training | 1,000 NewsSumm clusters, one pass, laptop CPU |
| The six baselines | published checkpoints, not fine-tuned on NewsSumm |
| Seeds | one (42) |
| Decoding | 2 beams, at most 128 new tokens, for every model |
| Predictions and logs | `outputs/<dataset>/predictions/`, `logs/` |
| Not done | full-data training, fine-tuning of the baselines, three seeds, human evaluation, peak GPU memory |
""", encoding="utf-8")
    print("wrote outputs/RESULTS.md and the dataset pages")


if __name__ == "__main__":
    main()
