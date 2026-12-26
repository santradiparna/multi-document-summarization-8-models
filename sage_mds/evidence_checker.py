"""Module 9: source support for names and numbers, cross-source number conflicts, and sentence evidence pointers.

This is an automatic proxy. It finds names and numbers that occur nowhere in the source articles. It cannot see a
wrong relation between correct names, so it is not a measure of factual accuracy.
"""
import re

import numpy as np

STOP = set("the a an and or but if in on at to for from by with of as is was are were be been it its he she they his her their this that "
           "these those i we you mr mrs ms dr monday tuesday wednesday thursday friday saturday sunday january february march april may june "
           "july august september october november december".split())


def numbers(s):
    return {x.replace(",", "").rstrip(".") for x in re.findall(r"\d[\d,]*\.?\d*", s)}


def names(s):
    """Capitalised words that do not open a sentence."""
    out = set()
    for sent in re.split(r"(?<=[.!?])\s+|\n+", s):
        toks = re.findall(r"[A-Za-z][A-Za-z'’-]*", sent)
        out |= {re.sub(r"['’]s$", "", t).lower() for t in toks[1:] if t[0].isupper() and len(t) > 1}
    return out - STOP


def facts(s):
    return numbers(s) | names(s)


def support(summary, source_words, source_numbers):
    """(supported, total, unsupported list) over the names and numbers of a summary."""
    nu, na = numbers(summary), names(summary)
    bad = sorted((nu - source_numbers) | {n for n in na if n not in source_words})
    return len(nu) + len(na) - len(bad), len(nu) + len(na), bad


def source_index(docs):
    text = "\n".join(f"{d['headline']}\n{d['date']}\n{d['source']}\n{d['text']}" if isinstance(d, dict) else d for d in docs)
    words = {re.sub(r"['’]s$", "", w) for w in re.findall(r"[a-z][a-z'’-]*", text.lower())}
    return words, numbers(text)


def number_conflicts(sent_rows):
    """Pairs of similar sentences from different articles whose numbers differ. Candidates for review, not proven contradictions."""
    out = []
    bag = [(r["doc"], set(re.findall(r"[a-z]{3,}", r["sentence"].lower())), numbers(r["sentence"]), r["sentence"]) for r in sent_rows]
    for i, (d1, w1, n1, s1) in enumerate(bag):
        for d2, w2, n2, s2 in bag[i + 1:]:
            if d1 != d2 and n1 and n2 and n1 != n2 and not (n1 <= n2 or n2 <= n1) and len(w1 & w2) / max(len(w1 | w2), 1) >= 0.5:
                out.append({"a": s1, "b": s2, "only_a": sorted(n1 - n2), "only_b": sorted(n2 - n1)})
    return out


def pointers(summary, evidence):
    """Best source sentence for every summary sentence, by share of its content words found there."""
    out = []
    for s in [x for x in re.split(r"(?<=[.!?])\s+", summary) if x.strip()]:
        w = set(re.findall(r"[a-z0-9]{3,}", s.lower())) - STOP
        sc = [len(w & set(re.findall(r"[a-z0-9]{3,}", e["sentence"].lower()))) / max(len(w), 1) for e in evidence]
        k = int(np.argmax(sc)) if sc else -1
        out.append({"sentence": s, "doc": evidence[k]["doc"] if sc else None, "evidence": evidence[k]["sentence"] if sc else "",
                    "overlap": round(sc[k], 3) if sc else 0.0})
    return out
