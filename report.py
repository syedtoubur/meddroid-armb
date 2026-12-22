"""One report for a data run: what was refused, what was repaired, what was dropped, and whether to stop.

    from report import summary, show, breaches
    s = summary(records); show(s); why_stop = breaches(s, final=False)

It only counts what rewrite.py wrote into the records, so it can be run again later on rewrite_records.jsonl:
    python report.py rewrite_records.jsonl
"""
from __future__ import annotations

import collections
import json
import re
import sys

from checks import same_disease
from rewrite import N_DX, classify

# no_flag_pct: of 47 answers read by hand about 23 patients (49%) truly had no danger for today, so 50 was too tight for the final limit.
# limit: (field, "min" or "max", value, minimum number of answers before it counts)
LIMITS = [("pass_pct", "min", 75, 24), ("five_dx_pct", "min", 80, 20), ("no_flag_pct", "max", 60, 20), ("none_after_refusals_pct", "max", 20, 20),
          ("top_drop_pct", "max", 15, 24), ("crashes", "max", 0, 1), ("repeated_name", "max", 0, 1), ("null_rule_broken", "max", 0, 1)]
C = collections.Counter


def kind(problem: str) -> str:
    """A problem sentence without names and numbers, so equal mistakes are counted together."""
    t = re.sub(r"""(["']).{2,}?\1(?=[ ,:;.)]|$)""", "_", problem.replace("'against' for", "against for"))
    t = re.sub(r"\([^()]*(?:\([^()]*\)[^()]*)*\)?", "", re.sub(r"\b[A-Z]\d[0-9A-Z](?:\.[0-9A-Z]+)?\b", "CODE", t))
    return re.sub(r"\s+", " ", re.sub(r"\d+(?:\.\d+)?", "#", t))[:90].strip()


def summary(recs: list) -> dict:
    ok = [r for r in recs if r["status"] == "ok"]
    ans = [json.loads(r["dx"]["response"]) for r in ok]
    pct = lambda a, b: round(100 * a / b, 1) if b else 0.0  # noqa: E731
    refused, repaired, final = C(), C(), C()
    for r in recs:
        for x in r["log"]:
            for p in x.get("problems") or []:
                refused[(x["step"].replace("repair-", ""), kind(p))] += 1
            if x["step"] == "final":
                final.update({classify(p)[0] for p in x["problems"]})
        if r["status"] == "ok":
            repaired.update({x["part"] for x in r.get("repairs", [])})
    drops = C(kind(r.get("why", "?")) for r in recs if r["status"] != "ok")
    names = [[d["name"] for d in a["differential"]] for a in ans]
    return {
        "answers": len(recs), "kept": len(ok), "pass_pct": pct(len(ok), len(recs)),
        "first_try_pct": pct(sum(not r.get("repairs") for r in ok), len(recs)), "kept_after_repair": sum(bool(r.get("repairs")) for r in ok),
        "five_dx_pct": pct(sum(len(n) == N_DX for n in names), len(ok)),
        "repeated_name": sum(len({x.lower() for x in n}) < len(n) for n in names),
        "same_disease_left": sum(any(same_disease(n[i], n[j]) for i in range(len(n)) for j in range(i)) for n in names),
        "null_rule_broken": sum((a["anchoring"] is None) != (r["scenario"] == "none") for a, r in zip(ans, ok)),
        "no_flag_pct": pct(sum(a["redFlags"] == ["none"] for a in ans), len(ok)),
        "none_after_refusals_pct": pct(sum(bool(r.get("none_after_refusals")) for r in ok), len(ok)),
        "crashes": sum(r.get("why", "").startswith("error") for r in recs),
        "top_drop_pct": pct(drops.most_common(1)[0][1], len(recs)) if drops else 0.0,
        "questions_left_out": sum(bool(r.get("qt_left_out")) for r in ok),
        "codes": dict(C(h for r in ok for *_x, h in r.get("codes", []))),
        "codes_changed": sum(a != b for r in ok for _, a, b, h in r.get("codes", []) if h not in ("official", "kept")),
        "calls_per_answer": round(sum(r["calls"] for r in recs) / max(1, len(recs)), 1),
        "by_kind": {f"{k}/{s}": f"{sum(r['status'] == 'ok' for r in recs if (r['kind'], r['scenario']) == (k, s))}/{sum((r['kind'], r['scenario']) == (k, s) for r in recs)}"
                    for k, s in sorted({(r["kind"], r["scenario"]) for r in recs})},
        "found_at_end": dict(final), "repaired": dict(repaired), "drops": drops.most_common(8),
        "refused": [(*k, n) for k, n in refused.most_common(15)],
        "examples": {k: next(r["id"] for r in recs if r["status"] != "ok" and kind(r.get("why", "?")) == k) for k, _ in drops.most_common(8)},
    }


def breaches(s: dict, final: bool = False) -> list:
    """Limits that are crossed. During a run the first answers are given time (last column of LIMITS)."""
    out = []
    for f, side, v, n in LIMITS:
        if f == "no_flag_pct" and not final:     # before the review the teacher still misses dangers; the reviewer finds them (31 of 33 in the probe)
            v = 85
        base = s["kept"] if f in ("five_dx_pct", "no_flag_pct", "none_after_refusals_pct") else s["answers"]
        if (final and base or base >= n) and (s[f] < v if side == "min" else s[f] > v):
            out.append(f"{f} is {s[f]} (limit: {'at least' if side == 'min' else 'at most'} {v})")
    if final and s["answers"] and not s["kept"]:
        out.append("no answer was kept")
    return out


def show(s: dict, title: str = "REPORT") -> None:
    print(f"\n=== {title}: {s['kept']} of {s['answers']} answers kept ({s['pass_pct']}%), {s['first_try_pct']}% without a repair at the end, {s['kept_after_repair']} saved by a repair")
    print(f"    5 diagnoses {s['five_dx_pct']}% | repeated names {s['repeated_name']} | null rule broken {s['null_rule_broken']} | no red flag {s['no_flag_pct']}% "
          f"(of these after refusals only: {s['none_after_refusals_pct']}% of answers) | calls per answer {s['calls_per_answer']} | crashes {s['crashes']} "
          f"| question pairs left out {s['questions_left_out']}")
    print(f"    codes (changed {s['codes_changed']}):", s["codes"])
    print("    kept by kind:", s["by_kind"])
    print("    wrong at the end -> repaired:", {k: f"{s['repaired'].get(k, 0)} of {n}" for k, n in s["found_at_end"].items()})
    print("    why answers were dropped:"); [print(f"      {n:4d}  {k}   e.g. {s['examples'][k]}") for k, n in s["drops"]]
    print("    what was refused on the way (step, reason, times):"); [print(f"      {n:4d}  {a}: {b}") for a, b, n in s["refused"]]
    b = breaches(s, final=True); print("    LIMITS:", "all kept" if not b else "CROSSED: " + "; ".join(b), flush=True)


if __name__ == "__main__":
    show(summary([json.loads(x) for x in open(sys.argv[1]) if x.strip()]))
