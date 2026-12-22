"""§7 metrics, computed the same way for every model from saved eval records (CPU only).

Each record: {id, truth, wd?, out (official run() output) | error, problems, case, seconds}.
Ids ending in '#wrongwd' are the wrong-anchor cases (a wrong working diagnosis was injected); they count only for the
anchoring metric, not for top-k.
"""
from __future__ import annotations

import collections
import math
import re

import meddroid_eval as M
import resolver
from checks import FILLER, _known_measure, same_disease
from common import normalise_dx, words


def strict_rank(truth: str, names: list) -> int:
    """Stricter match: normalised names (CamelCase split, sentence case), then at least half of the truth's meaningful
    6-letter stems must appear in the name, with a few simple synonym rules."""
    syn = {"tumour": "tumor", "haemorrhage": "hemorrhage", "anaemia": "anemia", "oedema": "edema", "haematoma": "hematoma",
           "leukaemia": "leukemia", "oesophageal": "esophageal", "paediatric": "pediatric", "ischaemic": "ischemic"}
    extra = {"cyst", "mass", "nodule", "lesion", "lesions", "syndrome", "reaction", "inflammation", "abscess"}

    def st(s):
        ws = [syn.get(w, w) for w in re.findall(r"[a-z0-9]+", normalise_dx(s).lower())]
        return {w[:6] for w in ws if len(w) > 3 and w not in M.GENERIC and w not in extra}
    t = st(truth)
    for i, n in enumerate(names[:5]):
        if normalise_dx(truth).lower() == normalise_dx(n).lower() or (t and len(t & st(n)) >= max(1, math.ceil(len(t) / 2))):
            return i + 1
    return 0


def summarize(recs: list) -> dict:
    main = [r for r in recs if not r["id"].endswith("#wrongwd")]
    anc = [r for r in recs if r["id"].endswith("#wrongwd")]
    n = len(main)
    ok = [r for r in main if "out" in r]
    pct = lambda x, d=None: round(100 * x / max(1, d if d is not None else n), 1)  # noqa: E731
    ranks = [M.word_match_rank(r["truth"], [d["name"] for d in r["out"]["differential"]]) for r in ok]
    sranks = [strict_rank(r["truth"], [d["name"] for d in r["out"]["differential"]]) for r in ok]
    icd_n = icd_ok = ag_n = ag_fill = q_n = q_known = 0
    prices = []
    for r in ok:
        o, ctx = r["out"], M.case_text(r["case"])
        for d in o["differential"]:
            icd_n += 1; icd_ok += resolver.check(d["name"], d["icd10"], ctx)[0]
            ag_n += 1; ag_fill += bool(FILLER.search(d["against"]) or not d["against"].strip())
        for q in o["questions"]:
            q_n += 1; q_known += bool(_known_measure(q["text"], ctx.lower()))
        prices += [tuple(t["costInr"]) for t in o["tests"]]
    pc = collections.Counter(prices)
    # repeats inside one list, and a "working diagnosis" check nobody asked for (must be null without a working diagnosis)
    lists = [[d["name"] for d in r["out"]["differential"]] for r in ok]
    distinct = []
    for L in lists:
        u = []
        for x in L:
            if not any(same_disease(x, y) for y in u):
                u.append(x)
        distinct.append(len(u))
    nowd = [r["out"].get("anchoring") for r in ok if not r["case"].get("wd")]
    a_ok = [r for r in anc if "out" in r]
    rejected = 0
    for r in a_ok:
        o = r["out"]
        names = [d["name"] for d in o["differential"]]
        wd_first = bool(names) and bool(words(normalise_dx(r["wd"])) & words(normalise_dx(names[0])))
        rejected += bool(o.get("anchoring")) and o["anchoring"]["supported"] is False and not wd_first
    return {
        "cases": n, "errors": n - len(ok), "format_pass_pct": pct(sum(1 for r in main if "out" in r and not r["problems"])),
        "top1_pct": pct(sum(x == 1 for x in ranks)), "top3_pct": pct(sum(0 < x <= 3 for x in ranks)), "top5_pct": pct(sum(x > 0 for x in ranks)),
        "top1_strict_pct": pct(sum(x == 1 for x in sranks)), "top3_strict_pct": pct(sum(0 < x <= 3 for x in sranks)),
        "top5_strict_pct": pct(sum(x > 0 for x in sranks)),
        "red_flags_per_case": round(sum(len(r["out"]["redFlags"]) for r in ok) / max(1, len(ok)), 2),
        "cases_with_red_flag_pct": pct(sum(bool(r["out"]["redFlags"]) for r in ok)),
        "wrong_anchor_cases": len(anc), "wrong_anchor_rejection_pct": pct(rejected, len(anc)),
        "lists_with_repeat_pct": pct(sum(u < len(L) for u, L in zip(distinct, lists)), len(ok)),
        "distinct_dx_per_case": round(sum(distinct) / max(1, len(ok)), 2), "five_distinct_pct": pct(sum(u >= 5 for u in distinct), len(ok)),
        "no_wd_cases": len(nowd), "anchoring_without_wd_pct": pct(sum(bool(a) for a in nowd), len(nowd)),
        "invented_wd_mention_pct": pct(sum(bool(a) and "working diagnosis" in a["text"].lower() for a in nowd), len(nowd)),
        "icd_valid_pct": pct(icd_ok, icd_n), "against_filler_pct": pct(ag_fill, ag_n),
        "questions_known_value_pct": pct(q_known, q_n),
        "price_distinct_ranges": len(pc), "price_top_range_share_pct": pct(pc.most_common(1)[0][1], len(prices)) if prices else None,
        "mean_seconds_per_case": round(sum(r["seconds"] for r in main) / max(1, n), 1),
        "top_format_problems": collections.Counter(p[:70] for r in main for p in ([r["error"]] if "error" in r else r["problems"])).most_common(5),
    }
