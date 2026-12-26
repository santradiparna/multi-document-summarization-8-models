"""Module 3: text cleaning, sentence splitting, and reading CNN/DailyMail, Newsroom and IndoSum into the cluster format."""
import gzip
import json
import re

from .common import PROCESSED, RAW, load_split, split_ids, write_jsonl

SPLIT = re.compile(r"(?<=[.!?])[\"'”’)]*\s+(?=[\"'“‘(]*[A-Z0-9])|\n+")


def normalize(text):
    """Remove leftover markup and repeated spaces. Numbers, names, negations and quotations stay as they are."""
    return re.sub(r"[ \t\r\f\v]+", " ", re.sub(r"<[a-zA-Z/][^<>]{0,200}>", " ", text)).strip()


def sentences(text):
    return [s.strip() for s in SPLIT.split(normalize(text)) if s and len(s.split()) >= 4]


def shared_examples(dataset):
    """The test examples on which all models are compared, in data/processed/shared_<dataset>.jsonl.

    NewsSumm clusters come from the test split. The other datasets have one article per example and are read from
    data/raw/<dataset>_test.jsonl.gz with lines {"id", "articles", "references"}.
    """
    order, got = split_ids(dataset, "shared"), {}
    want = set(order)
    if dataset == "newssumm":
        got = {c["id"]: c for c in load_split("test") if c["id"] in want}
    else:
        with gzip.open(RAW / f"{dataset}_test.jsonl.gz", "rt", encoding="utf-8") as f:
            for e in map(json.loads, f):
                if e["id"] in want:
                    empty = {"source": "", "date": "", "headline": "", "category": ""}
                    got[e["id"]] = {"id": e["id"], "kind": "single", "docs": [{"text": a, "summary": e["references"][0], **empty} for a in e["articles"]]}
    if len(got) != len(order):
        raise RuntimeError(f"{dataset}: {len(order) - len(got)} shared examples are missing from the data")
    write_jsonl(PROCESSED / f"shared_{dataset}.jsonl", [got[i] for i in order])
