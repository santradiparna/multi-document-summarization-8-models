"""Module 5, agent A2: the cross-document aggregation layer on top of the frozen Flan-T5 encoder."""
import torch
from torch import nn


class Aggregator(nn.Module):
    """Tokens attend to one pooled vector per article. The output layer starts at zero, so training starts from plain T5."""

    def __init__(self, d, dim, heads, max_docs):
        super().__init__()
        self.max_docs = max_docs
        self.doc = nn.Embedding(max_docs, dim)
        self.agree = nn.Embedding(2, dim)  # 1 = the sentence is also reported by another article
        self.down, self.norm = nn.Linear(d, dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.up = nn.Linear(2 * dim, d)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)

    def forward(self, h, mask, doc, agree):
        doc = doc.clamp(max=self.max_docs - 1)
        x = self.norm(self.down(h)) + self.doc(doc) + self.agree(agree)
        onehot = nn.functional.one_hot(doc, self.max_docs).to(x.dtype) * mask.unsqueeze(-1)
        size = onehot.sum(1)
        pooled = onehot.transpose(1, 2) @ x / size.clamp(min=1).unsqueeze(-1)
        ctx, _ = self.attn(x, pooled, pooled, key_padding_mask=size == 0, need_weights=False)
        return h + self.up(torch.cat([x, ctx], -1))
