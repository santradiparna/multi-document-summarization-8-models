"""Fast unit tests without model weights: python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_mds.cluster_builder import cluster_kind, norm_hash  # noqa: E402
from sage_mds.evaluate import holm  # noqa: E402
from sage_mds.evidence_checker import facts, number_conflicts, numbers, source_index, support  # noqa: E402
from sage_mds.cross_document_encoder import Aggregator  # noqa: E402
from sage_mds.document_packer import Packer  # noqa: E402
from sage_mds.generator import LoRA  # noqa: E402
from sage_mds.preprocess import normalize, sentences  # noqa: E402
from sage_mds.reward_engine import length_penalty, redundancy  # noqa: E402

A = "Police in Delhi arrested 12 men on Monday after the market fire. The fire began at 5 am near the old gate. Officials said nobody was hurt in it."
B = "Police in Delhi arrested 14 men on Monday after the market fire. Shops will stay closed for a week, traders said. A probe has been ordered by the state."


class Tok:
    eos_token_id = 1

    def __call__(self, t, **k):
        f = lambda s: [2 + hash(w) % 500 for w in s.split()]
        return {"input_ids": f(t) if isinstance(t, str) else [f(s) for s in t]}


def cluster(*texts):
    return {"id": "x", "docs": [{"text": t, "summary": "Police arrested 12 men in Delhi", "date": f"2020-01-0{i + 1}", "headline": "", "source": "s"} for i, t in enumerate(texts)]}


class Tests(unittest.TestCase):
    def test_audit(self):
        self.assertEqual(norm_hash("A  b, C"), norm_hash("a b c"))
        self.assertEqual(cluster_kind([A, A]), "near_copy")
        self.assertEqual(cluster_kind([A, "Rain is expected in Chennai through the weekend, the weather office said today."]), "unrelated")

    def test_clusters_and_splits(self):
        """Similar headlines of the same day are joined; a cluster never falls into two splits."""
        import pandas as pd
        from sage_mds.cluster_builder import clean, cluster, split
        rows = [{"headline": f"Minister opens bridge number {i} in the city {w}", "article_text": f"Article {i} {w} " + "text " * 40,
                 "human_summary": "A summary of the event.", "published_date": f"2020-01-{i + 1:02d}"} for i in range(20) for w in ("today", "today!")]
        rows += [{**rows[0]}, {**rows[0], "article_text": ""}]  # an exact copy and an empty article are dropped
        f = split(cluster(clean(pd.DataFrame(rows))))
        self.assertEqual((len(f), f["heuristic_cluster_id"].nunique()), (40, 20))
        self.assertEqual(f.groupby("heuristic_cluster_id")["split"].nunique().max(), 1)
        self.assertEqual(f.groupby("split").size().to_dict(), {"test": 4, "train": 32, "validation": 4})

    def test_normalize(self):
        self.assertEqual(normalize("<p>Rs 1,200  was <b>not</b> paid</p>"), "Rs 1,200 was not paid")
        self.assertEqual(normalize("5 < 6 and 7 > 3"), "5 < 6 and 7 > 3")

    def test_support(self):
        words, nums = source_index([A])
        self.assertEqual(support("In Delhi 12 men were held", words, nums), (2, 2, []))
        self.assertEqual(support("In Mumbai 13 men were held", words, nums)[2], ["13", "mumbai"])
        self.assertEqual(numbers("Rs 1,200.50 and 3."), {"1200.50", "3"})
        self.assertIn("delhi", facts(A))

    def test_conflict(self):
        rows = [{"doc": 0, "sentence": sentences(A)[0]}, {"doc": 1, "sentence": sentences(B)[0]}]
        got = number_conflicts(rows)
        self.assertEqual((got[0]["only_a"], got[0]["only_b"]), (["12"], ["14"]))

    def test_packer(self):
        p = Packer(Tok(), 60)
        out = p.pack(cluster(A, B))
        self.assertLessEqual(len(out["ids"]), 60)
        self.assertEqual({e["doc"] for e in out["evidence"]}, {0, 1})  # no article is dropped entirely
        self.assertEqual(len(out["ids"]), len(out["doc"]), len(out["agree"]))
        self.assertEqual(Packer(Tok(), 400).pack(cluster(A, A))["omitted"], 0)
        self.assertEqual(len(Packer(Tok(), 400).pack(cluster(A, A))["evidence"]), 3)  # exact repeats are packed once

    def test_packer_gradient(self):
        """The score-function gradient must match a finite difference of log pi for the same choices."""
        p = Packer(Tok(), 60)
        t = p.features(cluster(A, B))
        class Replay:
            def __init__(s, rng): s.rng, s.lp, s.ks = rng, 0.0, []
            def choice(s, n, p):
                k = s.ks.pop(0) if s.replay else int(s.rng.choice(n, p=p))
                s.lp += np.log(p[k]); s.log.append(k)
                return k
        r = Replay(np.random.default_rng(0)); r.replay, r.log = False, []
        _, g = p.select(t, r)
        ks, eps = r.log, 1e-5
        for i in range(len(p.w)):
            v = []
            for sgn in (1, -1):
                p.w[i] += sgn * eps
                q = Replay(None); q.replay, q.ks, q.log = True, ks[:], []
                p.select(t, q); v.append(q.lp)
                p.w[i] -= sgn * eps
            self.assertAlmostEqual((v[0] - v[1]) / (2 * eps), g[i], places=4)

    def test_layers_start_neutral(self):
        h, mask = torch.randn(2, 7, 16), torch.tensor([[1] * 7, [1] * 4 + [0] * 3])
        doc, agree = torch.tensor([[0, 0, 0, 1, 1, 9, 9]] * 2), torch.zeros(2, 7, dtype=torch.long)
        a = Aggregator(16, 8, 2, 4)
        torch.testing.assert_close(a(h, mask, doc, agree), h)
        a(h, mask, doc, agree).sum().backward()
        self.assertGreater(a.up.weight.grad.abs().sum().item(), 0)
        base = torch.nn.Linear(16, 5, bias=False)
        torch.testing.assert_close(LoRA(base, 2, 4)(h), base(h))

    def test_packed_layer(self):
        """Inference packs the weights and merges the adapters; the result must equal the unpacked layer."""
        from sage_mds.inference import Packed
        torch.manual_seed(0)
        layer, x = LoRA(torch.nn.Linear(64, 96, bias=False), 4, 8), torch.randn(6, 1, 64)
        torch.nn.init.normal_(layer.b)
        torch.testing.assert_close(Packed(layer, 6)(x), layer(x).detach(), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(Packed(layer.base, 6)(x), layer.base(x).detach(), rtol=1e-4, atol=1e-4)

    def test_advantages(self):
        from sage_mds.rl_trainer import advantages
        a = advantages([1, 2, 3, 5, 5, 5], 3).reshape(2, 3)
        np.testing.assert_allclose(a.sum(1), 0, atol=1e-9)
        self.assertTrue(a[0, 0] < a[0, 1] < a[0, 2] and np.allclose(a[1], 0))

    def test_reward_terms(self):
        self.assertEqual(redundancy("a b c d e f"), 0)
        self.assertGreater(redundancy("a b c a b c a b c"), 0.5)
        self.assertEqual(length_penalty("w " * 80, 60, 120), 0)
        self.assertEqual(length_penalty("w " * 30, 60, 120), 0.5)
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


if __name__ == "__main__":
    unittest.main()
