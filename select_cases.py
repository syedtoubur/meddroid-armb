"""W1: pick the 400 train cases for Arm B and give each a working-diagnosis scenario. CPU only.

    python select_cases.py --train train.parquet --val val.parquet --test test.parquet --n 400 --out chunk400.jsonl

Rules (plan §5, §8 W1):
- same length filter and case shape as get_data.py (cc = first sentence, hx = whole case_prompt);
- parse diagnostic_reasoning into the clinician's alternatives; keep cases with >= 2 alternatives that are not the truth;
- at most 1 case per normalised diagnosis (the train set is dominated by a few diagnoses);
- stratified by journal: each journal gets at most ceil(n * its share) + 1 cases;
- scenario mix none 50% / wrong 35% / right 15% with seed 42 (as Notebook A); 'wrong' uses an alternative the authors
  initially suspected if there is one, else the first alternative; 'right' uses the truth.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re

import pandas as pd

from common import alternatives, looks_like_diagnosis, keep_row, make_case, normalise_dx

SCEN_W = {"none": 50, "wrong": 35, "right": 15}


def article_excerpt(text: str, n: int = 6000) -> str:
    """Prefer the Discussion section (what confirmed the diagnosis and why the others were excluded)."""
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    m = re.search(r"\b(?:Discussion|DISCUSSION)\b", t)
    return (t[m.start(): m.start() + n] if m and len(t) - m.start() > 800 else t[:n]).strip()


def select(df: pd.DataFrame, n: int = 400, seed: int = 42, exclude_ids: set = frozenset()) -> list:
    df = df[[keep_row(str(a), str(b)) for a, b in zip(df["case_prompt"], df["final_diagnosis"])]]
    rows = [r for r in df.to_dict("records") if str(r["pmcid"]) not in exclude_ids]
    share = collections.Counter(str(r.get("journal") or "?") for r in rows)
    total = sum(share.values())
    cap = {j: math.ceil(n * c / total) + 1 for j, c in share.items()}
    random.Random(seed).shuffle(rows)
    out, per_j, per_dx = [], collections.Counter(), set()
    stats = collections.Counter()
    for r in rows:
        truth = normalise_dx(r["final_diagnosis"].strip())
        k = truth.lower()
        j = str(r.get("journal") or "?")
        if k in per_dx:
            stats["dup_diagnosis"] += 1; continue
        if per_j[j] >= cap[j]:
            stats["journal_cap"] += 1; continue
        if k in re.sub(r"\s+", " ", str(r["case_prompt"])).lower():
            stats["case_states_diagnosis"] += 1; continue       # the case text already names the answer
        alts = alternatives(r.get("diagnostic_reasoning"), truth)
        if len(alts) < 2:
            stats["lt2_alternatives"] += 1; continue
        c = {"id": str(r["pmcid"]), **make_case(r["case_prompt"]), "truth": r["final_diagnosis"].strip(), "truth_norm": truth,
             "journal": j, "alternatives": alts, "reasoning": re.sub(r"\s+", " ", str(r.get("diagnostic_reasoning") or "")).strip(),
             "article": article_excerpt(r.get("text"))}
        out.append(c)
        per_dx.add(k); per_j[j] += 1
        if len(out) >= n:
            break
    rng = random.Random(seed)
    for c in out:
        s = rng.choices(list(SCEN_W), weights=list(SCEN_W.values()))[0]
        c["scenario"] = s
        if s == "wrong":
            good = [a for a in c["alternatives"] if looks_like_diagnosis(a["name"])] or c["alternatives"]
            alt = next((a for a in good if a["initial"]), good[0])
            c["wd"] = normalise_dx(alt["name"])
        elif s == "right":
            c["wd"] = c["truth_norm"]
        else:
            c["wd"] = None
    return out, stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--val"); ap.add_argument("--test")
    ap.add_argument("--n", type=int, default=400); ap.add_argument("--out", default="chunk400.jsonl")
    a = ap.parse_args()
    tr = pd.read_parquet(a.train)
    held = set()
    for p in (a.val, a.test):
        if p:
            held |= set(pd.read_parquet(p)["pmcid"].astype(str))
    overlap = held & set(tr["pmcid"].astype(str))
    print("train ids also in val/test (excluded):", len(overlap))
    cases, stats = select(tr, a.n, exclude_ids=held)
    with open(a.out, "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print("selected", len(cases), "skips", dict(stats))
    print("scenarios", collections.Counter(c["scenario"] for c in cases))
    print("journals", len({c["journal"] for c in cases}), "top", collections.Counter(c["journal"] for c in cases).most_common(5))
    print("alternatives per case: median", sorted(len(c["alternatives"]) for c in cases)[len(cases) // 2])
    print("wrong wd from an 'initially suspected' alternative:",
          sum(c["scenario"] == "wrong" and any(x["initial"] and normalise_dx(x["name"]) == c["wd"] for x in c["alternatives"]) for c in cases),
          "/", sum(c["scenario"] == "wrong" for c in cases))
