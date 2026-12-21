"""Data-quality report (plan §7, secondary table). CPU only.

    python quality_report.py --pairs train_json_pairs.jsonl --train train.parquet --name "Notebook A pilot"

Runs the §5.1 checks on every {id, kind, prompt, response} pair (truth looked up in train.parquet by pmcid) and prints
one JSON line `QUALITY_JSON {...}` plus 5 random examples. Arm B data passes by construction (it was filtered on these
checks), so this table shows how much junk another builder lets through. It is not a contest.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re

import meddroid_eval as M
import resolver
from checks import FILLER, _known_measure, check_dx, check_qt

CAT = [("icd", r"^ICD-10"), ("against", r"^'against'"), ("truth_first", r"must be the first entry"), ("fact_grounding", r"^fact f"),
       ("names", r"CamelCase|too vague|a finding|duplicates|already known"), ("red_flags", r"red flag"),
       ("anchoring", r"anchoring|working diagnosis"), ("likelihood", r"likelihood"), ("format", r"harness|validate|JSON|cite|fact ids"),
       ("q_known_value", r"already has a value"), ("q_effects", r"effects|differential number|same way"),
       ("q_count", r"exactly 3 questions|4 to 6 tests|ending with"), ("why_leaks", r"names the confirmed"),
       ("price", r"costInr|price table")]


def case_from_prompt(prompt: str) -> dict:
    body = prompt.split("\nCASE\n", 1)[1].split("\n\nJSON:")[0].split("\n\nDIFFERENTIAL")[0]
    c = {}
    for line in body.split("\n"):
        for k, lab in M.CASE_KEYS:
            if line.startswith(lab + ": "):
                c[k] = line[len(lab) + 2:]
    return c


def report(pairs: list, truth_by_id: dict, name: str, seed: int = 0) -> dict:
    res = {"name": name, "pairs": len(pairs), "dx": 0, "qt": 0, "pass": 0, "by_check": collections.Counter()}
    icd_ok = icd_n = filler = against_n = flags = q_known = q_n = 0
    prices = []
    for p in pairs:
        c, truth = case_from_prompt(p["prompt"]), truth_by_id.get(str(p["id"]))
        if p["kind"] == "dx":
            res["dx"] += 1
            probs = check_dx(p["response"], c, truth)
            o = M.pick_json(p["response"]) or {}
            ctx = M.case_text(c)
            for d in o.get("differential") or []:
                icd_n += 1; icd_ok += resolver.check(str(d.get("name")), str(d.get("icd10")), ctx)[0]
                against_n += 1; filler += bool(FILLER.search(str(d.get("against") or "")))
            flags += len([x for x in o.get("redFlags") or [] if x])
        else:
            res["qt"] += 1
            names = [l.split(". ", 1)[1] for l in p["prompt"].split("\nDIFFERENTIAL\n")[1].split("\n\nJSON")[0].split("\n")]
            probs = check_qt(p["response"], c, names, truth)
            o = M.pick_json(p["response"]) or {}
            low = M.case_text(c).lower()
            for q in o.get("questions") or []:
                q_n += 1; q_known += bool(_known_measure(str(q.get("text")), low))
            prices += [tuple(t.get("costInr") or []) for t in o.get("tests") or []]
        res["pass"] += not probs
        for cat, rx in CAT:
            if any(re.search(rx, x) for x in probs):
                res["by_check"][cat] += 1
    res["by_check"] = dict(res["by_check"].most_common())
    res["pass_pct"] = round(100 * res["pass"] / max(1, len(pairs)), 1)
    res["icd_valid_pct"] = round(100 * icd_ok / max(1, icd_n), 1)
    res["against_filler_pct"] = round(100 * filler / max(1, against_n), 1)
    res["red_flags_per_dx"] = round(flags / max(1, res["dx"]), 2)
    res["questions_known_value_pct"] = round(100 * q_known / max(1, q_n), 1)
    pc = collections.Counter(prices)
    res["price_distinct_ranges"] = len(pc)
    res["price_top_share_pct"] = round(100 * pc.most_common(1)[0][1] / max(1, len(prices)), 1) if prices else None
    res["examples"] = [{"id": p["id"], "kind": p["kind"], "response": p["response"][:1500]} for p in random.Random(seed).sample(pairs, min(5, len(pairs)))]
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True); ap.add_argument("--train", required=True); ap.add_argument("--name", default="pairs")
    a = ap.parse_args()
    import pandas as pd
    tr = pd.read_parquet(a.train, columns=["pmcid", "final_diagnosis"])
    truth = dict(zip(tr["pmcid"].astype(str), tr["final_diagnosis"].astype(str)))
    pairs = [json.loads(l) for l in open(a.pairs) if l.strip()]
    r = report(pairs, truth, a.name)
    ex = r.pop("examples")
    print("QUALITY_JSON " + json.dumps(r, ensure_ascii=False))
    for e in ex:
        print("EXAMPLE " + json.dumps(e, ensure_ascii=False))
