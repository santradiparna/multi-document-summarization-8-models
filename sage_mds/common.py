"""Paths, configuration and small helpers shared by all modules."""
import json
import os
import sys
import time
from pathlib import Path

import yaml

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
REPO = Path(__file__).resolve().parents[1]
CFG = {k: v for name in ("data", "model", "rl") for k, v in yaml.safe_load((REPO / f"configs/{name}.yaml").read_text(encoding="utf-8")).items()}
WORK = Path(os.environ.get("SAGE_WORK", REPO))  # results of a new run can be written to another folder
OUT, PROCESSED, LOGS = WORK / "outputs", WORK / "data/processed", WORK / "logs"
SPLITS = REPO / "data/splits"
RAW = Path(os.environ.get("MDS_DATA", REPO / "data/raw"))
DATASETS = ["newssumm", "cnn_dailymail", "newsroom", "indosum"]
sys.path.insert(0, str(REPO / "models"))  # core.metrics: the scorer used for every model


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def result_path(tag, kind):
    """tag is <dataset>/<system> or ablation/<system>; kind is predictions or metrics. Every dataset has its own folder."""
    group, system = tag.split("/")
    return OUT / group / kind / (system + (".jsonl" if kind == "predictions" else ".csv"))


def load_split(split):
    """Clusters with their article texts: train, validation, test (NewsSumm) or shared_<dataset>."""
    return read_jsonl(PROCESSED / f"{split}.jsonl")


def split_ids(dataset, name):
    return (SPLITS / dataset / f"{name}_ids.txt").read_text(encoding="utf-8").split("\n")


def references(cluster):
    return [d["summary"] for d in cluster["docs"] if d["summary"]]


def model_dir(name):
    return OUT / {"sft": "sft_best"}.get(name, name)


def logger(name):
    path = LOGS / f"{name.replace('/', '_')}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    t0 = time.time()

    def log(msg):
        line = f"[{time.time() - t0:7.0f}s] {msg}"
        print(line, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return log
