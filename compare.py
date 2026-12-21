"""Decision rule (plan change 9), fixed BEFORE any result is seen.

Main metric: top-5 with doctor-like matching on the 300 val cases = strict match, upgraded by the open-model judge
(judge.py) where it says the name is the same condition, a more specific form, or its category.
Gate: format pass >= 98% (a broken format scores zero on hidden cases).
Comparison: paired, on the same cases, exact McNemar test (two-sided). "Better" needs p < 0.05; otherwise "no clear
difference". Every other metric is reported as secondary.

    python compare.py summary_dir      # reads eval records eval_<tag>/shard*.jsonl (+ judged_<tag>.json if present)
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

import meddroid_eval as M
from metrics import strict_rank

GATE_FORMAT = 98.0


def load(root: str, tag: str) -> dict:
    recs = [json.loads(l) for f in sorted(glob.glob(f"{root}/**/eval_{tag}/shard*.jsonl", recursive=True)) for l in open(f) if l.strip()]
    judged = {}
    for f in glob.glob(f"{root}/**/judged_{tag}.json", recursive=True):
        judged.update(json.load(open(f)))
    return {r["id"]: (r, judged.get(r["id"])) for r in recs if not r["id"].endswith("#wrongwd")}


def hit5(r, j) -> bool:
    if "out" not in r:
        return False
    if j is not None:                         # judge verdict on a disputed case: rank 1-5 or 0
        return 0 < j <= 5
    return strict_rank(r["truth"], [d["name"] for d in r["out"]["differential"]]) > 0


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the discordant counts b (A right, B wrong) and c (A wrong, B right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def compare(root: str, a: str, b: str) -> dict:
    A, B = load(root, a), load(root, b)
    ids = sorted(set(A) & set(B))
    ha = {i: hit5(*A[i]) for i in ids}
    hb = {i: hit5(*B[i]) for i in ids}
    fa = 100 * sum("out" in A[i][0] and not A[i][0]["problems"] for i in ids) / max(1, len(ids))
    fb = 100 * sum("out" in B[i][0] and not B[i][0]["problems"] for i in ids) / max(1, len(ids))
    nb = sum(ha[i] and not hb[i] for i in ids)
    nc = sum(hb[i] and not ha[i] for i in ids)
    p = mcnemar(nb, nc)
    verdict = ("no clear difference" if p >= 0.05 else (f"{b} better" if nc > nb else f"{a} better"))
    if fb < GATE_FORMAT:
        verdict += f"; {b} FAILS the format gate ({fb:.1f}% < {GATE_FORMAT}%)"
    return {"a": a, "b": b, "cases": len(ids), "top5_a_pct": round(100 * sum(ha.values()) / max(1, len(ids)), 1),
            "top5_b_pct": round(100 * sum(hb.values()) / max(1, len(ids)), 1), "only_a_right": nb, "only_b_right": nc,
            "mcnemar_p": round(p, 4), "format_a_pct": round(fa, 1), "format_b_pct": round(fb, 1), "verdict": verdict}


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    for a, b in (("base", "armB"), ("nbA", "armB"), ("base", "nbA")):
        try:
            print("COMPARE_JSON " + json.dumps(compare(root, a, b)))
        except Exception as e:  # noqa: BLE001
            print("compare", a, b, "skipped:", e)
