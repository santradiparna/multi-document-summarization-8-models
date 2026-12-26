"""Module 8: sequence-level policy gradient with a KL anchor to the supervised model.

The RL algorithm is REINFORCE with a leave-one-out baseline, trained off-policy on one shared pool of candidates that
were sampled from the SFT model. Per-token importance ratios, clipped and treated as constants, correct approximately for
the policy moving away from the SFT model. It is not PPO: there is no value network and no clipped surrogate objective.
Because every reward variant learns from the same candidates, the ablations differ only in the reward.
"""
import json
import time

import numpy as np
import torch

from .common import CFG, OUT, load_split, logger, model_dir, read_jsonl, write_jsonl
from .generator import Encoded
from .inference import load
from .reward_engine import Reward
from .sft_trainer import save, validate


def candidates():
    """Sample K summaries per cluster from the SFT policy and store tokens, log-probabilities and reward components."""
    c, log = CFG["rl"], logger("candidates")
    torch.manual_seed(CFG["seed"])
    model, enc, reward = load("sft"), Encoded("train"), Reward(load_split("train"))
    first = CFG["sft"]["clusters"]  # clusters not used for SFT, so rewards are not measured on memorised summaries
    order, out, t0 = list(range(first, first + c["clusters"])), [], time.time()
    for k in range(0, len(order), 5):
        idx = [i for i in order[k:k + 5] for _ in range(c["candidates"])]
        b, ids = enc.batch(idx), [enc.rows[i]["id"] for i in idx]
        seq = model.generate(b, num_beams=1, do_sample=True, top_k=0, top_p=1.0, temperature=1.0)
        lp = []
        with torch.no_grad():
            for j in range(0, len(idx), 4):
                part = {n: v[j:j + 4] for n, v in b.items()}
                lp.append(model.logits(part, seq[j:j + 4]).log_softmax(-1).gather(-1, seq[j:j + 4].unsqueeze(-1)).squeeze(-1))
        lp, texts = torch.cat(lp), model.text(seq)
        for n, (i, p) in enumerate(zip(idx, reward.parts(ids, texts))):
            m = seq_mask(seq[n:n + 1], model)[0]
            out.append({"row": i, "id": ids[n], "tokens": seq[n][m].tolist(), "logp": lp[n][m].tolist(), "text": texts[n], "parts": p})
        log(f"candidates {len(out)}/{len(order) * c['candidates']}")
    write_jsonl(OUT / "candidates.jsonl", out)
    (OUT / "candidates_info.json").write_text(json.dumps({"seconds": time.time() - t0, "n": len(out)}))


def seq_mask(seq, model):
    """True up to and including the first end token."""
    eos = seq == model.tok.eos_token_id
    return (eos.cumsum(1) - eos.int() == 0) & (seq != model.tok.pad_token_id)


def advantages(R, k):
    """Reward minus the mean reward of the other candidates of the same cluster, scaled to unit variance overall."""
    R = np.asarray(R, float).reshape(-1, k)
    A = R - (R.sum(1, keepdims=True) - R) / (k - 1)
    return (A / (A.std() + 1e-8)).ravel()


def rl(name="rl", off=(), kl=None, seed=None, check=False):
    c, log = CFG["rl"], logger(name)
    seed, kl = CFG["seed"] if seed is None else seed, c["kl"] if kl is None else kl
    torch.manual_seed(seed)
    model, enc, pool = load("sft"), Encoded("train"), read_jsonl(OUT / "candidates.jsonl")
    K, reward = c["candidates"], Reward([], off)
    A = advantages([reward.total(p["parts"]) for p in pool], K)
    opt = torch.optim.AdamW(model.params(), lr=c["lr"], weight_decay=0.0)
    order = np.random.default_rng(seed).permutation(len(pool) // K)
    curve, t0, steps = [], time.time(), len(order) // c["batch_clusters"]
    for u in range(steps):
        idx = [g * K + j for g in order[u * c["batch_clusters"]:(u + 1) * c["batch_clusters"]] for j in range(K)]
        rows, n = [pool[i] for i in idx], max(len(pool[i]["tokens"]) for i in idx)
        seq = torch.tensor([r["tokens"] + [0] * (n - len(r["tokens"])) for r in rows])
        old = torch.tensor([r["logp"] + [0.0] * (n - len(r["logp"])) for r in rows])
        m = torch.tensor([[1.0] * len(r["tokens"]) + [0.0] * (n - len(r["tokens"])) for r in rows])
        for g in opt.param_groups:
            g["lr"] = c["lr"] * min((u + 1) / 4, 1.0)
        lp = model.logits(enc.batch([r["row"] for r in rows]), seq).log_softmax(-1).gather(-1, seq.unsqueeze(-1)).squeeze(-1)
        ratio = (lp - old).detach().exp().clamp(1 / c["ratio_clip"], c["ratio_clip"])
        adv = torch.tensor(A[idx], dtype=torch.float32).unsqueeze(1)
        pg = -(adv * ratio * lp * m).sum() / m.sum()
        div = ((old - lp) * m).sum() / m.sum()  # Monte Carlo KL(SFT || policy) on the SFT samples
        opt.zero_grad(); (pg + kl * div).backward()
        torch.nn.utils.clip_grad_norm_(model.params(), c["clip"])
        opt.step()
        with torch.no_grad():
            seq_adv = ((lp - old) * m).sum(1) / m.sum(1)
            corr = float(np.corrcoef(seq_adv.numpy(), A[idx])[0, 1]) if u else 0.0
        curve.append({"update": u + 1, "pg_loss": pg.item(), "kl": div.item(), "gain_corr": corr})
        if (u + 1) % 5 == 0:
            log(json.dumps({k: round(float(np.mean([x[k] for x in curve[-5:]])), 4) for k in ("pg_loss", "kl", "gain_corr")} | {"update": u + 1}))
    info = {"updates": steps, "aggregator": True, "off": list(off), "kl": kl, "seed": seed, "seconds": time.time() - t0}
    save(model, name, info)
    (model_dir(name) / "curve.json").write_text(json.dumps(curve))
    log(f"trained in {info['seconds'] / 60:.1f} min")
    if check:
        info["val"] = v = validate(model, Encoded("validation"), Reward(load_split("validation")))
        save(model, name, info)
        log(f"validation {json.dumps({k: round(x, 4) for k, x in v.items()})}")
