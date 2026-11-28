"""Bilingual tokenizer evolved via Autoresearch (EXP-13/EXP-17).

Key finding (ABL-02, +5.12 pts on 560-skill benchmark):
  Naive CJK unigram+bigram indexing floods BM25 with 35-40 noisy single characters
  for every 20-char Chinese query, drowning out high-signal English/technical tokens
  (e.g. Vercel, Docker, SQLite, Playwright). Suppressing multi-char CJK unigrams
  while boosting English/technical terms by 1.6x produces the largest single
  accuracy gain in the entire pipeline.
"""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    {
        "的", "了", "是", "在", "我", "你", "他", "她", "它", "们", "这", "那", "个",
        "和", "与", "或", "及", "把", "被", "让", "给", "对", "为", "用", "去", "来",
        "到", "从", "里", "中", "上", "下", "有", "没", "不", "也", "都", "就", "还",
        "很", "太", "真", "挺", "帮", "请", "一下", "一个", "怎么", "什么", "哪些",
        "这个", "那个", "可以", "需要", "想要", "帮我", "进行", "使用",
        "the", "a", "an", "to", "of", "in", "for", "on", "with", "and", "or", "is",
        "are", "be", "this", "that", "when", "use", "user", "skill", "by", "as", "it",
    }
)

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_./][a-zA-Z0-9]+)*|[\u4e00-\u9fff]+")


def tokenize_weighted(text: str) -> list[tuple[str, float]]:
    """Return weighted (token, weight) pairs for bilingual CJK + EN/tech text."""
    if not text:
        return []
    out: list[tuple[str, float]] = []
    for chunk in TOKEN_RE.findall(text.lower()):
        if "\u4e00" <= chunk[0] <= "\u9fff":
            n = len(chunk)
            if n == 1:
                if chunk not in STOPWORDS:
                    out.append((chunk, 0.7))
            else:
                for i in range(n - 1):
                    bg = chunk[i : i + 2]
                    if bg not in STOPWORDS:
                        out.append((bg, 1.0))
                if n <= 3:
                    for ch in chunk:
                        if ch not in STOPWORDS:
                            out.append((ch, 0.35))
        else:
            if chunk not in STOPWORDS and len(chunk) >= 2:
                out.append((chunk, 1.6))
            if any(sep in chunk for sep in "-_./"):
                for part in re.split(r"[-_./]+", chunk):
                    if part and part not in STOPWORDS and len(part) >= 2:
                        out.append((part, 1.3))
    return out


def is_mostly_english(text: str) -> bool:
    """Detect English-only / low-CJK skill descriptions so synthetic Chinese summaries can prefix them."""
    if not text:
        return False
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return cjk < max(6, int(len(text) * 0.08))
