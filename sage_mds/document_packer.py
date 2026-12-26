"""Module 3: build the model input from the selected evidence, with a marker at the start of every article.

The record keeps the source article of every token and every selected sentence, and how many sentences were left out.
"""
from .salience_selector import SalienceSelector


class Packer(SalienceSelector):
    def pack(self, cluster, mode="learned"):
        """Return token ids, one document index and one agreement flag per token, and the evidence record."""
        table = self.features(cluster)
        rows, _, _, _, n_docs = table
        if mode == "lead":  # ablation: equal share of the budget per article, from the top
            share, order = (self.budget - 8 - 6 * n_docs) // n_docs, []
            for d in range(n_docs):
                used = 0
                for j, r in enumerate(rows):
                    if r["doc"] == d and used + table[3][j] <= share:
                        order.append(j); used += table[3][j]
        else:
            order, _ = self.select(table)
        ids, doc, agree = list(self.tok("summarize:", add_special_tokens=False)["input_ids"]), [], []
        doc, agree, last = [0] * len(ids), [0] * len(ids), -1
        for j in order:
            r = rows[j]
            text = (f"Article {r['doc'] + 1}: " if r["doc"] != last else "") + r["text"]
            last = r["doc"]
            t = self.tok(text, add_special_tokens=False)["input_ids"]
            ids += t; doc += [r["doc"]] * len(t); agree += [int(len(r["docs"]) > 1)] * len(t)
        ids, doc, agree = ids[:self.budget - 1] + [self.tok.eos_token_id], doc[:self.budget - 1] + [0], agree[:self.budget - 1] + [0]
        return {"ids": ids, "doc": doc, "agree": agree,
                "evidence": [{"doc": rows[j]["doc"], "sentence": rows[j]["text"]} for j in order],
                "omitted": len(rows) - len(order)}
