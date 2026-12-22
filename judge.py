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

PROMPT = """You are a physician checking an answer key. Compare the CANDIDATE with the CONFIRMED diagnosis and answer with one word.

SAME: both names mean the same disease (a synonym, an abbreviation, an old name, or only a different word order or spelling).
  Confirmed "Chickenpox", candidate "Varicella" -> SAME
SPECIFIC: the candidate is NARROWER. It is the confirmed disease plus extra detail (subtype, site, cause or stage), so every patient with the candidate has the confirmed disease.
  Confirmed "Pneumonia", candidate "Lobar pneumonia" -> SPECIFIC
CATEGORY: the candidate is BROADER. It names a disease group that the confirmed disease belongs to, so every patient with the confirmed disease has the candidate.
  Confirmed "Lobar pneumonia", candidate "Pneumonia" -> CATEGORY
  Also CATEGORY: the same disease with a detail of the confirmed name left out (age group, size, site, cause, grade or stage).
  Confirmed "Severe juvenile idiopathic scoliosis", candidate "Scoliosis" -> CATEGORY
NO: anything else. This includes a different disease in the same organ, a different subtype of the same group, a disease that only shares symptoms or a cause, a complication, a symptom, and vague words such as "infection", "tumor", "benign lesion" or "other".
  Confirmed "Gout", candidate "Septic arthritis" -> NO
  Confirmed "Lobar pneumonia", candidate "Aspiration pneumonia" -> NO

Check the direction: narrower candidate = SPECIFIC, broader candidate = CATEGORY.

Confirmed: "{truth}"
Candidate: "{name}"
Answer (SAME, SPECIFIC, CATEGORY or NO):"""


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
