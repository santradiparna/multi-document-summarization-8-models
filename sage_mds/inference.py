"""Modules 6 and 9: resumable prediction runs, and sentence repair ("self-healing"), which is evaluated as a separate system."""
import json
import re
import time

import numpy as np
import torch

from .common import CFG, load_split, logger, model_dir, read_jsonl, result_path, write_jsonl
from .evidence_checker import source_index, support
from .generator import Encoded, Generator, LoRA


def load(system):
    """'zero' is plain Flan-T5 on the packed input. Any other name is a trained adapter folder."""
    if system == "zero":
        return Generator(False).eval()
    if system.endswith("_no_agg"):  # ablation: the aggregation layer is switched off at inference
        model = load(system[:-7])
        model.agg = None
        return model
    info = json.loads((model_dir(system) / "info.json").read_text())
    model = Generator(info["aggregator"])
    model.load_adapter({k: v for f in ("aggregator", "decoder_lora") for k, v in torch.load(model_dir(system) / f"{f}.pt").items()})
    return model.eval()


class Packed(torch.nn.Module):
    """A linear layer with its weight stored in oneDNN's blocked layout: the same float32 product, much faster on this CPU."""

    def __init__(self, lin, rows):
        super().__init__()
        w = lin.weight.detach().clone()
        if isinstance(lin, LoRA):  # base(x) + scale * x a' b' is one linear map with weight base + scale * b a
            w += lin.scale * (lin.b.detach() @ lin.a.detach())
        self.w = torch.ops.mkldnn._reorder_linear_weight(w, rows)
        self.weight = torch.empty(0)  # T5 reads the dtype of this attribute

    def forward(self, x):
        return torch.ops.mkldnn._linear_pointwise(x.contiguous(), self.w, None, "none", [], "")


def fast(model, rows):
    """Inference only: merge the adapters, pack every decoder weight, and drop the unpacked copies."""
    for block in model.t5.decoder.block:
        ff = block.layer[-1].DenseReluDense
        for name in ("wi_0", "wi_1", "wo"):
            setattr(ff, name, Packed(getattr(ff, name), rows))
        for attn in (block.layer[0].SelfAttention, block.layer[1].EncDecAttention):
            for name in ("q", "k", "v", "o"):
                setattr(attn, name, Packed(getattr(attn, name), rows))
    model.t5.lm_head = Packed(model.t5.lm_head, rows)
    return model


def predict(system, split, tag, beams=2, batch=12):
    """Length-sorted batches. The main comparison uses the baselines' decoding (2 beams, at most 128 new tokens)."""
    path = result_path(tag, "predictions")
    path.parent.mkdir(parents=True, exist_ok=True)
    log = logger(f"predict_{tag}")
    done = {r["id"] for r in read_jsonl(path)} if path.exists() else set()
    enc = Encoded(split)
    todo = sorted((i for r, i in enc.at.items() if r not in done), key=lambda i: -len(enc.rows[i]["ids"]))
    if not todo:
        return
    model, t0 = fast(load(system), batch * beams), time.time()
    with open(path, "a", encoding="utf-8") as f:
        for k in range(0, len(todo), batch):
            part = todo[k:k + batch]
            t = time.time()
            texts = model.text(model.generate(enc.batch(part), num_beams=beams))
            for i, s in zip(part, texts):
                f.write(json.dumps({"id": enc.rows[i]["id"], "prediction": s, "seconds": (time.time() - t) / len(part)}, ensure_ascii=False) + "\n")
            f.flush()
            if k // batch % 3 == 0:
                log(f"{tag} {k + len(part)}/{len(todo)} {(time.time() - t0) / (k + len(part)):.2f}s each")
    log(f"{tag} finished {len(todo)} in {(time.time() - t0) / 60:.1f} min")


def repair(system, ids, tag, rounds=2, draws=4):
    """Find the first sentence holding a name or number absent from the sources, keep the text before it, redraw the
    rest `draws` times and accept the best-supported draw. If no draw helps, delete the sentence."""
    log = logger(f"predict_{tag}")
    torch.manual_seed(CFG["seed"])
    base = {r["id"]: r["prediction"] for r in read_jsonl(result_path(f"ablation/{system}", "predictions"))}
    src = {c["id"]: source_index(c["docs"]) for c in load_split("test") if c["id"] in set(ids)}
    enc, model, out, stats = Encoded("ablation"), fast(load(system), draws), [], {"flagged": 0, "redrawn": 0, "deleted": 0}
    bad = lambda t, i: len(support(t, *src[i])[2])
    for i in ids:
        text, t0 = base[i], time.time()
        stats["flagged"] += bad(text, i) > 0
        for _ in range(rounds):
            sents = re.split(r"(?<=[.!?])\s+", text)
            k = next((n for n, s in enumerate(sents) if bad(s, i)), None)
            if k is None:
                break
            prefix = " ".join(sents[:k])
            start = model.tok(prefix, add_special_tokens=False)["input_ids"] if prefix else []
            room = CFG["max_output_tokens"] - len(start)
            cands = []
            if room > 8:
                b = enc.batch([enc.at[i]] * draws)
                dec = torch.tensor([[0] + start] * draws)
                g = model.generate(b, decoder_input_ids=dec, num_beams=1, do_sample=True, top_p=0.9, temperature=0.7, max_new_tokens=room)
                cands = [c for c in model.text(g) if len(c.split()) >= 0.6 * len(text.split())]
            best = min(cands, key=lambda c: bad(c, i), default=None)
            if best is not None and bad(best, i) < bad(text, i):
                text = best; stats["redrawn"] += 1
            elif len(sents) > 1:
                text = " ".join(sents[:k] + sents[k + 1:]); stats["deleted"] += 1
            else:
                break
        out.append({"id": i, "prediction": text, "seconds": time.time() - t0})
    path = result_path(tag, "predictions")
    write_jsonl(path, out)
    path.with_name(path.stem + "_stats.json").write_text(json.dumps(stats))
    log(f"{tag}: {stats} mean {np.mean([r['seconds'] for r in out]):.2f}s")
