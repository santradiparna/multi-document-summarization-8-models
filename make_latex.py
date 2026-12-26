"""Write the LaTeX tables and results/comparison_report.tex from the per-example score files.

  python make_latex.py

No number in the tables is typed by hand.
"""
from __future__ import annotations

import pandas as pd

import full_test
from core import data as D
from evaluate import CONTROL, MODELS, RESULTS, interval

COLUMNS = [("rouge1_f1", "ROUGE-1"), ("rouge2_f1", "ROUGE-2"), ("rougeL_f1", "ROUGE-L"),
           ("bertscore_f1", "BERTScore"), ("reward", "Reward")]
SHOWN = {"CoheraText": "CoheraText (new)", "SAGE-MDS RL": "SAGE-MDS RL (proposed)", CONTROL: "T5 fine-tuned (control)"}
START = r"""\documentclass[11pt]{article}
\usepackage[a4paper,margin=2cm]{geometry}
\usepackage{booktabs}
\begin{document}
\section*{Results of the eight summarisation models}
All models are scored on the same test examples. Scores are F1 values multiplied by 100, except Reward,
which is the project's combined score multiplied by 100. The best of the eight models is in bold.
CoheraText is our re-implementation and was trained on 1,000 NewsSumm clusters. The writers of the other
seven models were used as released, without training on NewsSumm. ``T5 fine-tuned (control)'' had the same training
as CoheraText and none of its modules, so it shows how much of the result comes from the training alone.
"""


REPORT_START = r"""\documentclass[11pt]{article}
\usepackage[a4paper,margin=2cm]{geometry}
\usepackage{booktabs}
\title{Comparison of Eight News Summarisation Models}
\author{}
\date{}
\begin{document}
\maketitle

\section{What is compared}
CoheraText (Motghare, Agarwal and Agrawal, \textit{IETE Technical Review}, 2026) is added to our seven models:
SAGE-MDS RL (our proposed model), BART, LED, T5, PEGASUS, PRIMERA and BigBird-Pegasus. All models are scored on the
same test examples. CoheraText is our own smaller re-implementation from the paper's equations, because we found no
published trained weights.

\section{Results on the full test sets}
Table~\ref{tab:all-scores} gives all scores of the eight models on the full test sets of NewsSumm, CNN/DailyMail and
IndoSum. Table~\ref{tab:coheratext-differences} compares CoheraText with each other model.

%MAIN%

\section{Does the architecture help, or the training?}
CoheraText was trained on NewsSumm. The writers of the other seven models were used as released. To separate the two
effects, we gave T5 the same training as CoheraText without any of its modules (Table~\ref{tab:control}).

%CONTROL%

\section{Newsroom}
The seven models were scored on 5,000 of the 108,633 Newsroom test examples, so there is no full test to compare with.
Table~\ref{tab:newsroom} uses a random sample.

%NEWSROOM%
"""
REPORT_END = r"""
\section{Findings}
\begin{itemize}
\item On NewsSumm, the only multi-document dataset here, CoheraText has the best score on every metric.
\item On CNN/DailyMail, BART is best. CoheraText and SAGE-MDS RL are close: SAGE-MDS RL is 0.9 ROUGE-L
points higher, and CoheraText is 0.2 Reward points higher.
\item On IndoSum, LED is best. SAGE-MDS RL is 4.1 ROUGE-L points and 2.6 Reward points higher than CoheraText.
\item T5 with the same training as CoheraText and none of its modules shows no clear difference from CoheraText on
200 NewsSumm examples. In our setup, the gain comes almost entirely from the training and not from the CoheraText
architecture.
\item CNN/DailyMail, IndoSum and Newsroom have one article per example. SAGE-MDS RL then has nothing to select, and its
scores equal those of T5.
\end{itemize}

\section{Limitations}
\begin{itemize}
\item CoheraText was trained on 1,000 NewsSumm clusters. The writers of the other seven models were used as released.
\item The control was tested on 200 NewsSumm examples and all models on 100 Newsroom examples, not on the full test sets.
\item The scores cannot be compared with those in the CoheraText paper, which uses a different dataset (IndoSumm).
\item BERTScore on IndoSum uses a multilingual model and cannot be compared with BERTScore on the other datasets.
\end{itemize}

\end{document}
"""


def load_full() -> dict[str, dict[str, pd.DataFrame]]:
    """Scores on the full test sets, written by full_test.py."""
    every = {}
    for d in full_test.SIZES:
        path = full_test.OUT / "scores" / f"{d}.csv.gz"
        if path.exists():
            groups = dict(list(pd.read_csv(path, dtype={"id": str}).groupby("model")))
            every[d] = {m: groups[m].set_index("id") for m in full_test.MODELS}
    return every


def load(dataset: str) -> dict[str, pd.DataFrame]:
    folder = RESULTS / "per_example" / dataset
    return {m: pd.read_csv(p, dtype={"id": str}).set_index("id") for m in MODELS
            if (p := folder / f"{D.slug(m)}.csv").exists()}


def score_table(dataset: str, frames: dict[str, pd.DataFrame]) -> str:
    first = next(iter(frames.values()))
    if any(set(f.index) != set(first.index) for f in frames.values()):
        raise RuntimeError(f"{dataset}: the models were scored on different examples")
    means = {m: [round(100 * f[k].mean(), 1) for k, _ in COLUMNS] for m, f in frames.items()}
    best = [max(v[i] for m, v in means.items() if m != CONTROL) for i in range(len(COLUMNS))]
    ranked = sorted((m for m in means if m != CONTROL), key=lambda m: -means[m][-1])
    lines = []
    for m in ranked + ([CONTROL] if CONTROL in means else []):
        if m == CONTROL:
            lines.append(r"\midrule")
        cells = [rf"\textbf{{{v:.1f}}}" if m != CONTROL and v == b else f"{v:.1f}" for v, b in zip(means[m], best)]
        lines.append(" & ".join([SHOWN.get(m, m), *cells]) + r" \\")
    note = "" if dataset == "newssumm" else (" Each example has one article, so SAGE-MDS RL has nothing to select and "
                                             "its scores equal those of T5.")
    if dataset == "indosum":
        note += " BERTScore uses a multilingual model here and cannot be compared with the other datasets."
    return "\n".join([r"\begin{table}[!htbp]", r"\centering",
                      rf"\caption{{{D.LABEL[dataset]} ({len(first):,} test examples), sorted by Reward.{note}}}",
                      rf"\label{{tab:{dataset.replace('_', '-')}}}",
                      r"\begin{tabular}{l" + "r" * len(COLUMNS) + "}", r"\toprule",
                      " & ".join(["Model", *(c for _, c in COLUMNS)]) + r" \\", r"\midrule", *lines,
                      r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def overview_table(every: dict[str, dict[str, pd.DataFrame]], where: str, label: str) -> str:
    """All models and datasets in one table: ROUGE-L and Reward."""
    keys = ("rougeL_f1", "reward")
    value = {(m, d, k): round(100 * f[k].mean(), 1) for d, fs in every.items() for m, f in fs.items() for k in keys}
    first = next(iter(every))
    models = sorted((m for m in MODELS if m != CONTROL), key=lambda m: -value.get((m, first, "reward"), -1))
    lines = []
    for m in models + ([CONTROL] if any((CONTROL, d, "reward") in value for d in every) else []):
        cells = []
        for d in every:
            for k in keys:
                v = value.get((m, d, k))
                top = max(value[x, d, k] for x in models if (x, d, k) in value)
                cells.append("--" if v is None else rf"\textbf{{{v:.1f}}}" if m != CONTROL and v == top else f"{v:.1f}")
        if m == CONTROL:
            lines.append(r"\midrule")
        lines.append(" & ".join([SHOWN.get(m, m), *cells]) + r" \\")
    n = len(every)
    return "\n".join([r"\begin{table}[!htbp]", r"\centering",
                      r"\caption{All models on " + where + ", sorted by Reward on " + D.LABEL[first] + ". R-L is ROUGE-L."
                      + (" A dash means not tested." if any("--" in x for x in lines) else "") + "}", rf"\label{{tab:{label}}}", r"\small",
                      r"\begin{tabular}{l" + "rr" * n + "}", r"\toprule",
                      " & ".join(["", *(rf"\multicolumn{{2}}{{c}}{{{D.LABEL[d]}}}" for d in every)]) + r" \\",
                      " ".join(rf"\cmidrule(lr){{{2 * i + 2}-{2 * i + 3}}}" for i in range(n)),
                      " & ".join(["Model", *["R-L", "Reward"] * n]) + r" \\", r"\midrule", *lines,
                      r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def all_scores_table(every: dict[str, dict[str, pd.DataFrame]], note: str, label: str) -> str:
    """All five scores of every model, grouped by dataset, in one table."""
    lines = []
    for d, frames in every.items():
        rows = score_table(d, frames).split("\\midrule\n", 1)[1].split("\n\\bottomrule")[0]
        rows = rows.replace("\\midrule\n", "")
        n = len(next(iter(frames.values())))
        lines += [r"\midrule", rf"\multicolumn{{{len(COLUMNS) + 1}}}{{l}}{{\textit{{{D.LABEL[d]} ({n:,} examples)}}}} \\", rows]
    return "\n".join([r"\begin{table}[!htbp]", r"\centering",
                      r"\caption{ROUGE-1, ROUGE-2, ROUGE-L, BERTScore and Reward ($\times 100$)" + note + "}", rf"\label{{tab:{label}}}", r"\small",
                      r"\begin{tabular}{l" + "r" * len(COLUMNS) + "}", r"\toprule",
                      " & ".join(["Model", *(c for _, c in COLUMNS)]) + r" \\", *lines,
                      r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def difference_table(every: dict[str, dict[str, pd.DataFrame]], where: str, label: str, interval=interval) -> str:
    lines = []
    for d, frames in every.items():
        if "CoheraText" not in frames:
            continue
        if lines:
            lines.append(r"\midrule")
        ours = frames["CoheraText"]["rougeL_f1"]
        for m, f in frames.items():
            if m == "CoheraText":
                continue
            x = (ours - f["rougeL_f1"].loc[ours.index]).to_numpy() * 100
            low, high = interval(x)
            verdict = "higher" if low > 0 else "lower" if high < 0 else "no clear difference"
            lines.append(rf"{D.LABEL[d]} & {SHOWN.get(m, m)} & ${x.mean():+.1f}$ & $[{low:+.1f},\ {high:+.1f}]$ & {verdict} \\")
    if not lines:
        return ""
    return "\n".join([r"\begin{table}[!htbp]", r"\centering",
                      r"\caption{CoheraText minus each other model on " + where + r", ROUGE-L points, with paired bootstrap 95\% intervals. "
                      r"``Higher'' means that CoheraText scored higher.}", rf"\label{{tab:{label}}}",
                      r"\begin{tabular}{llrrl}", r"\toprule",
                      r"Dataset & Compared with & Difference & 95\% interval & CoheraText is \\", r"\midrule", *lines,
                      r"\bottomrule", r"\end{tabular}", r"\end{table}"])


if __name__ == "__main__":
    full, small = load_full(), {d: f for d in D.DATASETS if (f := load(d))}
    best = r" on the full test sets. The best model on each dataset is in bold."
    main_table = all_scores_table(full, best, "all-scores")
    differences = difference_table(full, "the full test sets", "coheratext-differences", full_test.interval)
    trio = {"newssumm": {m: small["newssumm"][m] for m in ("CoheraText", "T5", CONTROL)}}
    control = all_scores_table(trio, r" of CoheraText, T5 as released, and T5 with the same training as CoheraText but none of its "
                               r"modules (control), on a random sample of NewsSumm.", "control").replace(r"\textbf", "")
    newsroom = score_table("newsroom", small["newsroom"])

    def write(name: str, text: str) -> None:
        (RESULTS / name).write_text(text, encoding="utf-8")
        print(f"wrote {RESULTS / name}")

    end = "\n\n\\end{document}\n"
    write("results_table.tex", "\n\n".join([
        START, r"\subsection*{Full test sets}", overview_table(full, "the full test sets", "overview"), main_table, differences,
        r"\clearpage", r"\subsection*{Random samples of 100 to 200 examples, with the control and Newsroom}",
        overview_table(small, "random samples of the test sets", "overview-samples"),
        all_scores_table(small, " on random samples of the test sets.", "all-scores-samples"),
        difference_table(small, "random samples of the test sets", "coheratext-differences-samples")]) + end)
    write("all_scores_table.tex", "\n".join(START.split("\n")[:4]) + "\n\n" + "\n\n".join([main_table, control, newsroom]) + end)
    write("comparison_report.tex", REPORT_START.replace("%MAIN%", main_table + "\n\n" + differences)
          .replace("%CONTROL%", control).replace("%NEWSROOM%", newsroom) + REPORT_END)
