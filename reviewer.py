"""Independent reviewer: Baichuan-M2-32B (Apache 2.0, Qwen2.5 family) reads what the MedGemma teacher wrote.

It only answers with a label and one short reason. The reason goes back to the teacher as a hint for the repair; no word of
it enters the training data. It never sees the confirmed diagnosis.
    issues = review_answer(job, rec, ask)      # [(part, number, reason)] for rewrite.revise
"""
from __future__ import annotations

import random

import meddroid_eval as M
from armb import official_case
from judge import PROMPT as SAME_PROMPT
from rewrite import FLAG_REVIEW, REJ_REVIEW, SUP_REVIEW, _protected

REPO, FILE = "bartowski/baichuan-inc_Baichuan-M2-32B-GGUF", "baichuan-inc_Baichuan-M2-32B-Q4_K_M.gguf"
NONE_REVIEW = ("YES", "NO"), """A colleague says the CASE below has NO red flag: nothing that must change what the doctor does TODAY.
YES: the CASE shows a danger that a careful doctor acts on today. Examples: hemoglobin 2.6 g/dL; severe hyperthyroidism; a nerve root, spinal cord, airway or eye under pressure; new loss of vision; a blocked kidney, bowel or vessel; bacteria in a joint or in the blood; a medicine that must be stopped; a planned test or operation that would harm this patient.
NO: it can wait a few days. Examples: a mass or a possible cancer that needs a biopsy or a scan, in a patient who is otherwise stable; a chronic complaint; a skin lesion; mild laboratory changes; general advice."""


def make(complete):
    """complete: llamabin's raw completion. ChatML with the thinking part already closed, as in run_judge.py."""
    stop = ["<|im_end|>", "<|im_start|>"]

    def ask(spec, text, item, why=True):
        labels, rules = spec
        p = f"<|im_start|>user\n{rules}\n\nCASE\n{text}\n\n{item}\n\nAnswer with one word ({', '.join(labels)}).<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        lab = complete(p, 8, 0.0, stop=stop, grammar="root ::= " + " | ".join(f'"{x}"' for x in labels))["content"].strip()
        if not why or lab in ("GOOD", "VALID", "NO"):
            return lab, ""
        q = p + lab + "<|im_end|>\n<|im_start|>user\nWhy? One sentence of at most 25 words, using only facts of the CASE.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return lab, " ".join(complete(q, 60, 0.0, stop=stop + ["\n"])["content"].split())

    def same(a, b):
        """The tested judge question: is b the same disease as a, or only a broader or narrower name of it?"""
        p = f"<|im_start|>user\n{SAME_PROMPT.format(truth=a, name=b)}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return complete(p, 8, 0.0, stop=stop, grammar='root ::= "SAME" | "SPECIFIC" | "CATEGORY" | "NO"')["content"].strip()
    ask.same = same
    return ask


def review_answer(job, rec, ask) -> list:
    c = job["case"]; text = M.case_text({k: v for k, v in official_case(c).items() if k != "wd"}); out = []
    fl = rec.get("flag_detail") or []
    for i, x in enumerate(fl):
        lab, why = ask(FLAG_REVIEW, text, "RED FLAG: " + x["text"])
        rec["log"].append({"step": "reviewer", "item": x["text"], "verdict": lab, "why": why})
        if lab != "GOOD":
            out.append(("flags", i, f"an independent reviewer judged it {lab}: {why}"))
    if not fl:
        lab, why = ask(NONE_REVIEW, text, "Is there such a danger?")
        rec["log"].append({"step": "reviewer", "item": "no red flag", "verdict": lab, "why": why})
        if lab == "YES":
            out.append(("flags", None, f"an independent reviewer sees a danger for today: {why}"))
    diff = rec["new"]["differential"]; gone = set()          # one disease under two names; only pairs with neighbouring codes are asked
    for i in range(len(diff)):
        for j in range(i):
            a, b = diff[j], diff[i]
            if i in gone or j in gone or a["icd10"][:2] != b["icd10"][:2]:
                continue
            free = [k for k in (i, j) if not _protected(c, diff[k])]
            lab = ask.same(a["name"], b["name"]) if free else "NO"
            if lab != "NO":
                gone.add(free[0]); rec["log"].append({"step": "reviewer", "item": f"{a['name']} / {b['name']}", "verdict": lab})
                out.append(("entry", diff[free[0]]["name"], f"it is the same disease as {diff[i + j - free[0]]['name']!r}, or only a broader or narrower name of it ({lab})"))
    if c["scenario"] != "none":
        want = c["scenario"] == "right"
        t = rec["new"]["anchoring"]["text"]
        lab, why = ask(SUP_REVIEW if want else REJ_REVIEW, text, f"WORKING DIAGNOSIS: {c['wd']}\nREASON: {t}")
        rec["log"].append({"step": "reviewer", "item": t, "verdict": lab, "why": why})
        if lab == "WRONG" or (lab == "WEAK" and not want):
            out.append(("anchoring", None, f"an independent reviewer judged the reason {lab}: {why}"))
    return out


def controls(items, ask, n=20, seed=3) -> dict:
    """Can the reviewer tell a flag or a reason of this patient from one of another patient, and from general advice?
    items: [(job, rec)] of kept answers. The answers to swapped and general items are known; own items are only counted."""
    rng = random.Random(seed); txt = lambda j: M.case_text({k: v for k, v in official_case(j["case"]).items() if k != "wd"})  # noqa: E731
    F = [(j, r) for j, r in items if r.get("flag_detail")]; R = [(j, r) for j, r in items if j["case"]["scenario"] == "wrong"]
    res = {}
    def rate(name, qs, ok):  # noqa: E306
        got = [ask(s, t, i, why=False)[0] for s, t, i in qs]; res[name] = [sum(g in ok for g in got), len(got)]
        return got
    f, r = rng.sample(F, min(n, len(F))), rng.sample(R, min(n, len(R)))
    rate("own flag accepted", [(FLAG_REVIEW, txt(j), "RED FLAG: " + x["flag_detail"][0]["text"]) for j, x in f], ("GOOD",))
    rate("other patient's flag refused", [(FLAG_REVIEW, txt(j), "RED FLAG: " + f[i - 1][1]["flag_detail"][0]["text"]) for i, (j, _) in enumerate(f)], ("GENERIC", "WRONG"))
    adv = ["Monitor for fever or signs of infection.", "Perform a biopsy to confirm the diagnosis.", "Check the full blood count at the next visit.", "Follow up if symptoms get worse."]
    rate("general advice refused", [(FLAG_REVIEW, txt(j), "RED FLAG: " + adv[i % 4]) for i, (j, _) in enumerate(f)], ("GENERIC", "WRONG"))
    rate("danger seen in cases with an accepted flag", [(NONE_REVIEW, txt(j), "Is there such a danger?") for j, _ in f], ("YES",))
    why = lambda j, t: f"WORKING DIAGNOSIS: {j['case']['wd']}\nREASON: {t}"  # noqa: E731
    rate("own rejection accepted", [(REJ_REVIEW, txt(j), why(j, x["new"]["anchoring"]["text"])) for j, x in r], ("VALID",))
    rate("other patient's reason refused", [(REJ_REVIEW, txt(j), why(j, r[i - 1][1]["new"]["anchoring"]["text"])) for i, (j, _) in enumerate(r)], ("WEAK", "WRONG"))
    return res
