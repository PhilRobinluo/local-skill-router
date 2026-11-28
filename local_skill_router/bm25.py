"""Field-weighted Okapi BM25 index over skill metadata, synthetic queries, and body skeleton."""

from __future__ import annotations

import math
from collections import Counter

from .parser import SkillRecord
from .tokenizer import tokenize_weighted


class BM25Index:
    """Multi-field BM25 index (slug/name x3, short_cn x2.2, desc x2, synth x1.9, headings x1.3, body x0.8)."""

    def __init__(self, records: list[SkillRecord]) -> None:
        self.records = records
        self.N = len(records)
        self.doc_tfs: list[Counter[str]] = []
        self.doc_lens: list[float] = []
        self.df: Counter[str] = Counter()

        for rec in records:
            tf: Counter[str] = Counter()
            for tok, w in tokenize_weighted(f"{rec.slug} {rec.name}"):
                tf[tok] += 3.0 * w
            for tok, w in tokenize_weighted(rec.description):
                tf[tok] += 2.0 * w
            for tok, w in tokenize_weighted(rec.short_cn):
                tf[tok] += 2.2 * w
            for tok, w in tokenize_weighted(rec.synth_queries):
                tf[tok] += 1.9 * w
            for tok, w in tokenize_weighted(rec.headings):
                tf[tok] += 1.3 * w
            for tok, w in tokenize_weighted(rec.body_snippet):
                tf[tok] += 0.8 * w
            self.doc_tfs.append(tf)
            dlen = float(sum(tf.values()))
            self.doc_lens.append(dlen)
            for tok in tf:
                self.df[tok] += 1

        self.avgdl = (sum(self.doc_lens) / self.N) if self.N else 1.0

    def search(self, query: str, top_k: int = 60, k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
        q_pairs = tokenize_weighted(query)
        if not q_pairs or self.N == 0:
            return []
        q_w: dict[str, float] = {}
        for tok, w in q_pairs:
            q_w[tok] = q_w.get(tok, 0.0) + w

        scores: list[tuple[int, float]] = []
        for idx, tf in enumerate(self.doc_tfs):
            dlen = self.doc_lens[idx]
            if dlen <= 0:
                continue
            s = 0.0
            for tok, qw in q_w.items():
                f = tf.get(tok, 0.0)
                if f <= 0:
                    continue
                df = self.df[tok]
                idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1.0)
                denom = f + k1 * (1.0 - b + b * (dlen / self.avgdl))
                s += idf * ((f * (k1 + 1.0)) / denom) * min(qw, 2.5)
            if s > 0:
                scores.append((idx, s))
        scores.sort(key=lambda x: -x[1])
        return scores[:top_k]
