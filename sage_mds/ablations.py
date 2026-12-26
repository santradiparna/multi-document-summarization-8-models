"""Modules 4 and 10: the ablation variants, and agent A1 on its own (what does each packing rule keep, without a generator)."""
import json

import numpy as np
import pandas as pd

from .common import CFG, OUT, load_split, references
from .document_packer import Packer
from .evaluate import holm, paired
from .evidence_checker import facts
from .salience_selector import HAND, packing_reward

VARIANTS = {  # name -> arguments of rl_trainer.rl; everything else is identical to the full run
    "rl": {"check": True}, "rl_no_support": {"off": ("support",)}, "rl_no_coverage": {"off": ("coverage",)},
    "rl_no_redundancy": {"off": ("redundancy",)}, "rl_no_kl": {"kl": 0.0}, "rl_seed43": {"seed": 43},
}
RULES = ["learned", "hand", "lead", "concat"]


def _one(c):
    from transformers import AutoTokenizer
    global _P
    if "_P" not in globals():
        tok = AutoTokenizer.from_pretrained(CFG["checkpoint"])
        w = json.loads((OUT / "packer.json").read_text())["weights"]
        _P = {"learned": Packer(tok, CFG["max_input_tokens"], CFG["packer"]["sentences_max"], w),
              "hand": Packer(tok, CFG["max_input_tokens"], CFG["packer"]["sentences_max"], HAND)}
    p, refs, rows = _P["learned"], references(c), []
    source = p.tok("\n\n".join(d["text"] for d in c["docs"]), add_special_tokens=False)["input_ids"]
    want = set().union(*(facts(r) for r in refs))
    for rule in RULES:
        if rule == "concat":  # what a plain model sees: the joined articles, cut at the limit
            kept = source[:CFG["max_input_tokens"] - 4]
            text, n = p.tok.decode(kept), len(kept)
        else:
            q = _P["hand" if rule == "hand" else "learned"].pack(c, "lead" if rule == "lead" else "learned")
            text, n = " ".join(e["sentence"] for e in q["evidence"]), len(q["ids"])
        rows.append({"id": c["id"], "rule": rule, "kind": c["kind"], "docs": len(c["docs"]), "source_tokens": len(source), "tokens": n,
                     "rouge2_recall": packing_reward([{"text": text}], [0], refs, 0.0),
                     "fact_recall": len(want & facts(text)) / len(want) if want else np.nan})
    return rows


def main(workers=2):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        f = pd.DataFrame([r for rows in ex.map(_one, load_split("test"), chunksize=50) for r in rows])
    f.to_csv(OUT / "packing_per_cluster.csv", index=False)
    over = f[f.source_tokens > CFG["max_input_tokens"]]
    out = []
    for scope, g in (("all", f), ("over budget", over), ("over budget, not near-copy", over[over.kind.ne("near_copy")])):
        t = {k: x.set_index("id") for k, x in g.groupby("rule")}
        for m in ("rouge2_recall", "fact_recall"):
            stats = [paired(t["learned"], t[r], m, n=2000) for r in RULES[1:]]
            adj = holm([s["p"] for s in stats])
            out.append({"scope": scope, "metric": m, "rule": "learned", "clusters": len(t["learned"]), "mean": t["learned"][m].mean()})
            out += [{"scope": scope, "metric": m, "rule": r, "clusters": len(t[r]), "mean": t[r][m].mean(), "learned_minus": s["diff"],
                     "lo": s["lo"], "hi": s["hi"], "p_holm": a} for r, s, a in zip(RULES[1:], stats, adj)]
    d = pd.DataFrame(out)
    d.to_csv(OUT / "packing_ablation.csv", index=False)
    print(d.round(4).to_string())
    g = f[f.rule.eq("learned")]
    print("compression", (g.source_tokens / g.tokens).mean(), "over budget", (g.source_tokens > CFG["max_input_tokens"]).mean())


if __name__ == "__main__":
    main()
