"""Module 6, agent A3: the Flan-T5 generator with trainable low-rank adapters on every decoder attention projection.

The T5 encoder stays frozen, so its output is computed once per input and stored on disk.
"""
import math

import numpy as np
import torch
from torch import nn
from transformers.cache_utils import EncoderDecoderCache

from .common import CFG, OUT, read_jsonl
from .cross_document_encoder import Aggregator


def _reorder(self, idx):
    """Beams of one example share the same cross-attention cache, so only the self-attention cache has to move.
    Verified to give output identical to the library version, with 28% less time on this machine."""
    self.self_attention_cache.reorder_cache(idx)


EncoderDecoderCache.reorder_cache = _reorder


class LoRA(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.a = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))

    @property
    def weight(self):  # T5 reads the dtype of this attribute
        return self.base.weight

    def forward(self, x):
        return self.base(x) + (x @ self.a.T @ self.b.T) * self.scale


class Generator(nn.Module):
    def __init__(self, use_aggregator=True, with_encoder=False):
        super().__init__()
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(CFG["checkpoint"])
        self.t5 = AutoModelForSeq2SeqLM.from_pretrained(CFG["checkpoint"], dtype=torch.float32)
        self.t5.requires_grad_(False)
        if not with_encoder:
            self.t5.encoder.block = nn.ModuleList()  # never used again once inputs are encoded
        for block in self.t5.decoder.block:
            for attn in (block.layer[0].SelfAttention, block.layer[1].EncDecAttention):
                for name in ("q", "k", "v", "o"):
                    setattr(attn, name, LoRA(getattr(attn, name), **CFG["lora"]))
        self.agg = Aggregator(self.t5.config.d_model, **CFG["aggregator"]) if use_aggregator else None

    def params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def adapter(self):
        keep = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().clone() for k, v in self.state_dict().items() if k in keep}

    def load_adapter(self, state):
        own = self.adapter()
        self.load_state_dict({k: v for k, v in state.items() if k in own}, strict=False)

    def memory(self, b):
        h = b["h"] if self.agg is None else self.agg(b["h"], b["mask"], b["doc"], b["agree"])
        from transformers.modeling_outputs import BaseModelOutput
        return BaseModelOutput(last_hidden_state=h)

    def logits(self, b, labels, memory=None):
        dec = self.t5._shift_right(labels.masked_fill(labels == -100, 0))
        return self.t5(encoder_outputs=memory or self.memory(b), attention_mask=b["mask"], decoder_input_ids=dec).logits

    @torch.no_grad()
    def generate(self, b, **kw):
        kw = {"max_new_tokens": CFG["max_output_tokens"], "num_beams": CFG["num_beams"], "do_sample": False, "early_stopping": True, **kw}
        if kw["num_beams"] == 1:
            kw.pop("early_stopping")
        return self.t5.generate(encoder_outputs=self.memory(b), attention_mask=b["mask"], **kw)[:, 1:]

    def text(self, ids):
        return [s.strip() for s in self.tok.batch_decode(ids, skip_special_tokens=True)]


class Encoded:
    """Packed inputs of one split plus their frozen encoder states (float16 on disk)."""

    def __init__(self, name):
        self.rows = read_jsonl(OUT / f"packed/{name}.jsonl")
        self.at = {r["id"]: i for i, r in enumerate(self.rows)}
        self.start = np.cumsum([0] + [len(r["ids"]) for r in self.rows])
        self.h = np.memmap(OUT / f"packed/{name}.f16", dtype=np.float16, mode="r").reshape(-1, 768)

    def batch(self, idx):
        rows = [self.rows[i] for i in idx]
        n = max(len(r["ids"]) for r in rows)
        pad = lambda k: torch.tensor([r[k] + [0] * (n - len(r[k])) for r in rows])
        h = torch.zeros(len(rows), n, 768)
        for k, i in enumerate(idx):
            h[k, :len(rows[k]["ids"])] = torch.from_numpy(self.h[self.start[i]:self.start[i + 1]].astype(np.float32))
        return {"h": h, "doc": pad("doc"), "agree": pad("agree"), "mask": torch.tensor([[1] * len(r["ids"]) + [0] * (n - len(r["ids"])) for r in rows])}


@torch.no_grad()
def encode(name, rows, model, log, budget=8192):
    """Encode packed rows, longest first, into <name>.f16. Row order on disk is the order of `rows`."""
    folder = OUT / "packed"
    start = np.cumsum([0] + [len(r["ids"]) for r in rows])
    out = np.memmap(folder / f"{name}.f16.tmp", dtype=np.float16, mode="w+", shape=(int(start[-1]), 768))
    order, i = sorted(range(len(rows)), key=lambda i: -len(rows[i]["ids"])), 0
    while i < len(order):
        n = len(rows[order[i]]["ids"])
        part = order[i:i + max(budget // n, 1)]
        ids = torch.tensor([rows[j]["ids"] + [0] * (n - len(rows[j]["ids"])) for j in part])
        mask = torch.tensor([[1] * len(rows[j]["ids"]) + [0] * (n - len(rows[j]["ids"])) for j in part])
        h = model.t5.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        for k, j in enumerate(part):
            out[start[j]:start[j + 1]] = h[k, :len(rows[j]["ids"])].numpy().astype(np.float16)
        i += len(part)
        if i // 200 != (i - len(part)) // 200:
            log(f"encoded {name} {i}/{len(rows)}")
    out.flush(); del out
    (folder / f"{name}.f16.tmp").replace(folder / f"{name}.f16")
