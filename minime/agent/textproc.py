"""Shared bilingual (Chinese/English) lexical tokenizer for BM25 retrieval, C4 slot matching and HIM Jaccard.

`AndroidIntent` / `FingerTip-20K` instructions are predominantly Chinese without whitespace
(e.g. "用原子笔记记待办"). Treating a whole CJK run as one token gives zero lexical overlap with
"记录待办", so we emit:
  - lowercase ASCII alphanumeric words (underscores split: `home_address` -> `home`, `address`)
  - CJK character unigrams
  - CJK character bigrams computed strictly *within* contiguous CJK runs
"""

from __future__ import annotations

import re

_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")


def tokenize_mixed(text: str) -> list[str]:
    """Return ASCII words + CJK unigrams + within-run CJK bigrams (order-preserving, duplicates kept)."""
    if not text:
        return []
    tokens: list[str] = [w.lower() for w in _ASCII_WORD_RE.findall(text)]
    for run in _CJK_RUN_RE.findall(text):
        tokens.extend(run)
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens
