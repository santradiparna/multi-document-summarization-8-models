"""Command line of SAGE-MDS RL: python -m sage_mds <stage> [names]

  audit                          modules 1 and 2: data audit, clusters, frozen splits
  pack                           modules 3 and 4: train agent A1 and pack the inputs
  encode train validation ablation ablation_lead     frozen encoder states
  sft, candidates                module 7, then the shared candidate pool for RL
  rl [variant ...]               module 8; variants are listed in ablations.py
  shared <dataset ...>           pack and encode the shared test examples of a dataset
  summarize <sft|rl> <dataset ...>
  ablate <system[:greedy|:lead] ...>      predictions for the ablation study
  repair <system>                module 9: sentence repair
  score <dataset|ablation>/<system> ...   module 10: metrics
  tables                         all result tables from the saved metrics
"""
import json
import os
import sys

from .common import CFG, OUT, load_split, logger, read_jsonl, split_ids, write_jsonl

NAMES = {"rl": "SAGE_MDS_RL", "sft": "SAGE_SFT"}


def pack():
    from transformers import AutoTokenizer

    from .document_packer import Packer
    from .evidence_checker import number_conflicts
    from .salience_selector import FEATURES, train_packer
    log, tok, c = logger("packer"), AutoTokenizer.from_pretrained(CFG["checkpoint"]), CFG["packer"]
    packer = Packer(tok, CFG["max_input_tokens"], c["sentences_max"])
    history, n = train_packer(packer, load_split("train"), c["epochs"], c["lr"], c["coverage_weight"], CFG["seed"], log)
    (OUT / "packer.json").write_text(json.dumps({"features": FEATURES, "weights": packer.w.tolist(), "clusters_over_budget": n, "history": history}))
    keep = CFG["sft"]["clusters"] + CFG["rl"]["clusters"]  # the generator uses only these; the packer was trained on all
    wanted = set(split_ids("newssumm", "ablation"))
    test = [r for r in load_split("test") if r["id"] in wanted]
    for name, rows, mode in (("train", load_split("train")[:keep], "learned"), ("validation", load_split("validation"), "learned"),
                             ("ablation", test, "learned"), ("ablation_lead", test, "lead")):
        write_jsonl(OUT / f"packed/{name}.jsonl", [{"id": r["id"], **packer.pack(r, mode)} for r in rows])
        log(f"packed {name} {len(rows)}")
    flags = {r["id"]: number_conflicts(packer.pack(r)["evidence"]) for r in load_split("test")}
    (OUT / "number_conflicts_test.json").write_text(json.dumps({k: v for k, v in flags.items() if v}, ensure_ascii=False, indent=1), encoding="utf-8")


def encode(name):
    import torch

    from .generator import Generator, encode as run
    model = Generator(False, with_encoder=True).eval()
    model.t5.decoder.block = torch.nn.ModuleList()
    run(name, read_jsonl(OUT / f"packed/{name}.jsonl"), model, logger(f"encode_{name}"))


def shared(dataset):
    """Pack and encode the test examples on which all eight models are compared. Skipped when already done."""
    from transformers import AutoTokenizer

    from .document_packer import Packer
    from .preprocess import shared_examples
    if (OUT / f"packed/shared_{dataset}.f16").exists():
        return
    shared_examples(dataset)
    packer = Packer(AutoTokenizer.from_pretrained(CFG["checkpoint"]), CFG["max_input_tokens"], CFG["packer"]["sentences_max"],
                    json.loads((OUT / "packer.json").read_text())["weights"])
    write_jsonl(OUT / f"packed/shared_{dataset}.jsonl", [{"id": r["id"], **packer.pack(r)} for r in load_split(f"shared_{dataset}")])
    encode(f"shared_{dataset}")


def summarize(system, dataset):
    from .inference import predict
    predict(system, f"shared_{dataset}", f"{dataset}/{NAMES[system]}")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    stage, args = sys.argv[1], sys.argv[2:]
    if stage == "audit":
        from .data_audit import main as audit
        audit()
    elif stage == "pack":
        pack()
    elif stage in ("encode", "shared"):
        for a in args:
            (encode if stage == "encode" else shared)(a)
    elif stage == "sft":
        from .sft_trainer import sft
        sft()
    elif stage == "candidates":
        from .rl_trainer import candidates
        candidates()
    elif stage == "rl":
        from .ablations import VARIANTS
        from .rl_trainer import rl
        for a in args or ["rl"]:
            rl(a, **VARIANTS[a])
    elif stage == "summarize":
        for d in args[1:]:
            summarize(args[0], d)
    elif stage == "ablate":  # greedy decoding for the variants, 2 beams for the main systems; _no_agg switches agent A2 off
        from .inference import predict
        for a in args:
            name, _, mode = a.partition(":")
            split = "ablation_lead" if mode == "lead" else "ablation"
            predict(name, split, f"ablation/{name}{'_' + mode if mode else ''}", **({"beams": 1, "batch": 20} if mode else {}))
    elif stage == "repair":
        from .inference import repair
        repair(args[0], split_ids("newssumm", "ablation"), f"ablation/{args[0]}_repair")
    elif stage == "score":
        from .evaluate import score
        for t in args:
            score(t)
    elif stage == "tables":
        from .tables import main as tables
        tables()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    import torch
    torch.set_num_threads(int(os.environ.get("SAGE_THREADS", 6)))
    main()
