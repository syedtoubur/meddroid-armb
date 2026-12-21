"""Open-model judge for disputed cases (plan change 10), run once per evaluated model on a GPU.

A case is disputed when the official word match and the strict match disagree on whether the truth is in the top 5.
For each such case an open medical model (MedGemma, same HAI-DEF terms) is asked, for each of the top-5 names in
order: is it the same condition as the confirmed diagnosis, a more specific form of it, or its category? The first
'yes' gives the rank. This copies how the host's doctors match (synonyms and more specific names count; a broader
category gets partial credit, counted here as a hit only if the category is named).
Writes judged_<tag>.json {id: rank (0 = none)} used by compare.py.
"""
from __future__ import annotations

import json
import re

import meddroid_eval as M
from metrics import strict_rank

PROMPT = """You are a physician checking an answer key. Confirmed diagnosis: "{truth}". Candidate: "{name}".
Answer with one word: SAME (same condition or a synonym), SPECIFIC (a more specific form of it), CATEGORY (its correct broader category), or NO."""


def disputed(recs: list) -> list:
    out = []
    for r in recs:
        if "out" not in r or r["id"].endswith("#wrongwd"):
            continue
        names = [d["name"] for d in r["out"]["differential"]][:5]
        a = M.word_match_rank(r["truth"], names) > 0
        b = strict_rank(r["truth"], names) > 0
        if a != b:
            out.append(r)
    return out


def judge(recs: list, chat) -> dict:
    """chat(messages, max_tokens, temperature) -> response json (llamabin.serve(...)[1].chat)."""
    res = {}
    for r in disputed(recs):
        rank = 0
        for i, n in enumerate([d["name"] for d in r["out"]["differential"]][:5]):
            j = chat([{"role": "user", "content": PROMPT.format(truth=r["truth"], name=n)}], 8, 0.0)
            ans = ((j.get("choices") or [{}])[0].get("message") or {}).get("content", "").upper()
            if re.search(r"\b(SAME|SPECIFIC|CATEGORY)\b", ans):
                rank = i + 1
                break
        res[r["id"]] = rank
    return res
