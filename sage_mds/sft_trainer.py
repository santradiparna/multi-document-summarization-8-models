"""Module 7: supervised fine-tuning with teacher forcing. The result (outputs/sft_best) is the control for the RL model."""
import json
import time

import numpy as np
import torch

from .common import CFG, load_split, logger, model_dir, references
from .generator import Encoded, Generator
from .reward_engine import PARTS, Reward


def medoid(refs):
    """The article summary closest to the others: the supervised target when a cluster has several."""
    if len(refs) < 3:
        return max(refs, key=lambda r: len(r.split()))
    from rouge_score import rouge_scorer
    s = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return max(refs, key=lambda r: np.mean([s.score(o, r)["rougeL"].fmeasure for o in refs if o is not r]))


def validate(model, enc, reward, n=None):
    model.eval()
    ids, texts = [], []
    order = sorted(range(len(enc.rows) if n is None else n), key=lambda i: -len(enc.rows[i]["ids"]))
    for i in range(0, len(order), 10):
        part = order[i:i + 10]
        texts += model.text(model.generate(enc.batch(part)))
        ids += [enc.rows[j]["id"] for j in part]
    parts = reward.parts(ids, texts)
    return {**{k: float(np.mean([p[k] for p in parts])) for k in PARTS}, "reward": float(np.mean([reward.total(p) for p in parts])),
            "words": float(np.mean([len(t.split()) for t in texts]))}


def save(model, name, info):
    """Two files, one per trained part. The frozen Flan-T5 weights are not stored."""
    folder, state = model_dir(name), model.adapter()
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({k: v for k, v in state.items() if k.startswith("agg.")}, folder / "aggregator.pt")
    torch.save({k: v for k, v in state.items() if not k.startswith("agg.")}, folder / "decoder_lora.pt")
    (folder / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


def sft(name="sft"):
    c, log = CFG["sft"], logger(name)
    torch.manual_seed(CFG["seed"])
    model, enc, val = Generator(True), Encoded("train"), Encoded("validation")
    target = {x["id"]: medoid(references(x)) for x in load_split("train")}
    opt = torch.optim.AdamW(model.params(), lr=c["lr"], weight_decay=0.01)
    rng = np.random.default_rng(CFG["seed"])
    steps = c["epochs"] * (c["clusters"] // c["batch"])
    order = np.concatenate([rng.permutation(c["clusters"]) for _ in range(c["epochs"])])
    log(f"trainable parameters {sum(p.numel() for p in model.params()):,}; steps {steps}")
    curve, t0 = [], time.time()
    for step in range(steps):
        idx = order[step * c["batch"]:(step + 1) * c["batch"]].tolist()
        lab = model.tok([target[enc.rows[i]["id"]] for i in idx], truncation=True, max_length=CFG["max_output_tokens"], padding=True, return_tensors="pt")
        labels = lab["input_ids"].masked_fill(lab["attention_mask"] == 0, -100)
        for g in opt.param_groups:
            g["lr"] = c["lr"] * min((step + 1) / 5, (steps - step) / steps * 1.1, 1.0)
        model.train()
        loss = torch.nn.functional.cross_entropy(model.logits(enc.batch(idx), labels).flatten(0, 1), labels.flatten(), ignore_index=-100)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.params(), 1.0)
        opt.step()
        curve.append({"step": step + 1, "loss": loss.item()})
        if (step + 1) % 5 == 0:
            log(f"step {step + 1}/{steps} loss {np.mean([x['loss'] for x in curve[-5:]]):.4f}")
    seconds = time.time() - t0
    save(model, name, {"steps": steps, "aggregator": True, "seconds": seconds})
    (model_dir(name) / "curve.json").write_text(json.dumps(curve))
    log(f"trained in {seconds / 60:.1f} min")
    v = validate(model, val, Reward(load_split("validation")))
    save(model, name, {"steps": steps, "aggregator": True, "seconds": seconds, "val": v})
    log(f"validation {json.dumps({k: round(x, 4) for k, x in v.items()})}")
