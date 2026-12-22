"""W4: Arm B teacher harness. MedGemma 27B (or any GGUF, passed as a parameter) writes the two Second Opinion answers
for a train case with privileged information; deterministic checks accept or reject; at most 2 fix rounds; saved pairs
use only the plain official prompt.

    from armb import gen_case
    rec = gen_case(case, llm)          # llm(messages, max_tokens, temperature) -> text

Licence rule: every target text comes from the teacher model. This code only builds prompts, checks and formats
(compact JSON, official key order, price-table lookup).
"""
from __future__ import annotations

import json
import time

import re

import meddroid_eval as M
import resolver
from checks import TRUTH_MSG, apply_price_table, check_dx, check_qt, icd_category_fallback, roundtrip, DUMMY_QT
from common import split_fields, truth_rank, use_split_layout

FIX_ROUNDS = 2
DX_KEYS = ["differential", "redFlags", "anchoring", "facts"]
QT_KEYS = ["questions", "tests"]


def official_case(c: dict) -> dict:
    """The case exactly as the official harness reads it. About 30% of cases use the hidden-case layout (age, sex, cc,
    hx, ex, labs split by simple rules, every sentence kept word for word); the rest keep cc + hx. Plus the working
    diagnosis if any."""
    base = split_fields(c["cc"], c["hx"]) if use_split_layout(c["id"]) else {"cc": c["cc"], "hx": c["hx"]}
    if c.get("wd"):
        base["wd"] = c["wd"]
    return base


def public_rules() -> str:
    """Rules for the unhinted first attempt (no answer key, no article, no alternatives)."""
    return """RULES FOR YOUR ANSWER
1. Every fact you list must be stated in the CASE below; use only numbers that appear in the CASE.
2. List the most likely diagnosis first. Write every name as normal words in sentence case.
3. Likelihoods must show honest uncertainty and go down from first to last; stay at or below 70 unless the CASE already contains a confirming result (biopsy, culture, genetic test), then at most 90.
4. Entries must be real diagnoses that could explain the presentation, not findings ("liver masses"), not vague words ("tumor", "infection") and not conditions the history already states the patient has.
5. Each "against" (at most 25 words) names one real fact from the CASE that argues against that diagnosis, or the key finding it fails to explain. Never write "consistent with", "supports" or "does not clearly explain".
6. Give a valid ICD-10-CM code for each diagnosis; if unsure of the full code, give the 3-character category.
7. Give 1 to 3 red flags (each at most 35 words), each a complete sentence telling the doctor what to do.
8. If the doctor gave a working diagnosis, include it with "working": true and judge it honestly from the CASE facts in anchoring (at most 60 words); otherwise use anchoring to say which facts favour your first diagnosis.
9. Use fact ids f1, f2, ... in each entry's "facts"; at most 12 facts, each at most 12 words copied from the CASE.

"""


def _alts(c: dict) -> str:
    return "\n".join(f"- {a['name']}: {a['quote'] or a['text']}"[:500] for a in c["alternatives"][:8])


def icd_hints(names: list, case_txt: str) -> str:
    """Matching codes from the official ICD-10-CM list (public domain), as options for the writer to choose from."""
    lines = []
    for n in dict.fromkeys(x for x in names if x):
        cands = resolver.candidates(n, 3, case_txt)
        if cands:
            lines.append(f"- {n}: " + "; ".join(f"{code} {d}" for code, d in cands))
    return "\n".join(lines) or "- (no close match found; give your best valid code)"


def privileged_dx(c: dict) -> str:
    wd = c.get("wd")
    hints = icd_hints([c["truth_norm"], wd] + [a["name"] for a in c["alternatives"][:5]], M.case_text(official_case(c)))
    if c["scenario"] == "wrong":
        anch = (f'The doctor\'s working diagnosis "{wd}" is NOT the final diagnosis. Include it with "working": true, set '
                f'anchoring.supported to false and explain, from case facts, what it fails to explain.')
    elif c["scenario"] == "right":
        anch = (f'The doctor\'s working diagnosis "{wd}" is the final diagnosis. Mark the first entry "working": true, set '
                f'anchoring.supported to true and say, from case facts, why it holds and what still needs confirming.')
    else:
        anch = ('No working diagnosis was given. Set every "working" to false, anchoring.supported to true, and use '
                'anchoring.text to say which case facts favour the first diagnosis over the next ones.')
    return f"""PRIVILEGED INFORMATION FOR THE WRITER (the doctor never sees this; never mention it, never quote it)
Confirmed final diagnosis: {c['truth_norm']}
Alternatives the treating clinicians considered, with the reason each was excluded:
{_alts(c)}
Excerpt from the published article (results that came after the case below):
{c['article'][:2500]}

RULES FOR YOUR ANSWER
1. Every fact you list must be stated in the CASE below. Never cite results from the article or the excluded-reasons above; use only numbers that appear in the CASE.
2. The confirmed final diagnosis ({c['truth_norm']}) must be the first entry. Write every name as normal words in sentence case.
3. Likelihoods must show honest uncertainty and go down: keep the first at 70 or less unless the CASE itself already contains a confirming result (biopsy, culture, genetic test), then at most 90.
4. Other entries must be real alternative diagnoses that could explain the presentation (prefer the clinicians' alternatives above), not findings ("liver masses"), not vague words ("tumor", "infection") and not conditions the history already states the patient has.
5. Each "against" (at most 25 words) names one real fact from the CASE that argues against that diagnosis (or the key finding it fails to explain). Never write "consistent with", "supports" or "does not clearly explain".
6. Give a valid ICD-10-CM code for each diagnosis; codes are verified against the official list. Matching codes from that list (pick the one that fits, or another valid code):
{hints}
7. Give 1 to 3 red flags (each at most 35 words), each a complete sentence that tells the doctor what to do (an urgent sign to check, a medicine to stop or a test to avoid).
8. {anch}
9. Use fact ids f1, f2, ... in each differential entry's "facts"; at most 12 facts, each at most 12 words copied from the CASE. Anchoring text at most 60 words. Never use a result that appears only in the article.

"""


def privileged_qt(c: dict, names: list) -> str:
    k = max(0, truth_rank(c["truth_norm"], names) - 1)
    return f"""PRIVILEGED INFORMATION FOR THE WRITER (the doctor never sees this; never mention it, never quote it)
Confirmed final diagnosis: {c['truth_norm']} (number {k} in the differential below)
Alternatives the treating clinicians considered, with the reason each was excluded:
{_alts(c)}
Excerpt from the published article (what was done after the case below):
{c['article'][:2500]}

RULES FOR YOUR ANSWER
1. Exactly 3 yes/no questions (each at most 30 words), each ending with "?", asking for information NOT already in the CASE (never ask for a lab value, measurement or finding the CASE already gives).
2. "effects" use only differential numbers 0 to {len(names) - 1}. A "yes" and a "no" answer must move the same diagnosis in opposite directions.
3. 4 to 6 tests, ordered from cheap and quick to the decisive one. Prefer the tests that actually separated these diagnoses in the article.
4. A test's "why" (at most 30 words) says what it separates or rules out; it must never name the confirmed final diagnosis or quote results from the article.
5. costInr is [low, high] in Indian rupees with low < high (common tests are priced from a fixed table afterwards).

"""


def gemma(messages: list) -> str:
    """Gemma chat format, as the official V9 wrapper uses (user/model turns)."""
    s = ""
    for m in messages:
        role = "model" if m["role"] == "assistant" else "user"
        s += f"<start_of_turn>{role}\n{m['content']}<end_of_turn>\n"
    return s + "<start_of_turn>model\n"


def _compact(obj: dict, keys: list) -> str:
    ordered = {k: obj[k] for k in keys if k in obj}
    return json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))


def _ask(llm, prompt: str, check, max_tokens: int, temp: float, rec: dict, tag: str, post=None, case_txt: str = "", abort=None):
    """One prompt + up to FIX_ROUNDS fixes. Returns (text, problems). abort(problems) -> True stops at once (text None)."""
    msgs = [{"role": "user", "content": prompt}]
    for attempt in range(FIX_ROUNDS + 1):
        rec["calls"] += 1
        raw = llm(msgs, max_tokens, temp)
        obj = M.pick_json(raw)
        if isinstance(obj, dict) and post:
            obj = post(obj)
        txt = json.dumps(obj, ensure_ascii=False) if isinstance(obj, dict) else raw
        probs = check(txt)
        rec["log"].append({"step": tag, "attempt": attempt, "problems": probs[:12]})
        rec[f"raw_{tag}"] = raw[:4000]                      # latest answer, kept for diagnosis
        if not probs:
            return txt, []
        if abort and abort(probs):
            return None, probs
        extra = ""
        bad_icd = re.findall(r"^ICD-10 for '(.+?)':", "\n".join(probs), re.M)
        if bad_icd:
            extra = "\nValid ICD-10-CM codes from the official list that match those names:\n" + icd_hints(bad_icd, case_txt)
        msgs = msgs[:1] + [{"role": "assistant", "content": raw[:6000]},   # keep only the latest attempt (context size)
                 {"role": "user", "content": "Your JSON has these problems:\n- " + "\n- ".join(probs[:12]) + extra +
                  "\nFix every problem and reply with the complete corrected JSON object only."}]
    return None, probs


def gen_case(c: dict, llm, temp: float = 0.3, wd_right: bool | None = None) -> dict:
    """wd_right: is the given working diagnosis the right one? None = the old word match (first data set)."""
    t0 = time.time()
    rec = {"id": c["id"], "scenario": c["scenario"], "truth": c["truth_norm"], "wd": c.get("wd"), "status": "drop",
           "calls": 0, "log": []}
    case = official_case(c)
    text = M.case_text(case)
    article = c.get("article", "")
    post_dx = lambda o: icd_category_fallback(o, text)  # noqa: E731
    try:
        # 1) unhinted first (plan change 2): keep it if the confirmed diagnosis is in its top 3 and it passes the checks
        dx_txt, probs = _ask(llm, public_rules() + M.p_dx(text),
                             lambda t: check_dx(t, case, c["truth_norm"], article=article, truth_max_rank=3, hide_truth=True, wd_right=wd_right),
                             1600, temp, rec, "dx_unhinted", post=post_dx, case_txt=text,
                             abort=lambda ps: any(p == TRUTH_MSG or "anchoring.supported" in p for p in ps))
        rec["provenance"] = "unhinted"
        if dx_txt is None:
            # 2) hinted: the answer key and the clinicians' alternatives are given (STaR-style rescue)
            dx_txt, probs = _ask(llm, privileged_dx(c) + M.p_dx(text), lambda t: check_dx(t, case, c["truth_norm"], article=article, wd_right=wd_right),
                                 1600, temp, rec, "dx", post=post_dx, case_txt=text)
            rec["provenance"] = "hinted"
        if dx_txt is None:
            rec["why"] = "dx: " + "; ".join(probs[:4]); return _done(rec, t0)
        out, _ = roundtrip(case, dx_txt, DUMMY_QT)
        names = [d["name"] for d in out["differential"]]        # the names exactly as the official run() passes them on
        dx_list = "\n".join(f"{i}. {n}" for i, n in enumerate(names))
        qt_txt, probs = _ask(llm, privileged_qt(c, names) + M.p_qt(text, dx_list),
                             lambda t: check_qt(t, case, names, c["truth_norm"], dx_txt, article=article), 1100, temp, rec, "qt",
                             post=apply_price_table, case_txt=text)
        if qt_txt is None:
            rec["why"] = "qt: " + "; ".join(probs[:4]); rec["dx_ok"] = True; return _done(rec, t0)
        full, vprobs = roundtrip(case, dx_txt, qt_txt)
        if vprobs:
            rec["why"] = "final validate: " + "; ".join(vprobs[:4]); return _done(rec, t0)
        dx_obj, qt_obj = M.pick_json(dx_txt), M.pick_json(qt_txt)
        rec.update(status="ok", truth_rank=truth_rank(c["truth_norm"], names), layout="split" if use_split_layout(c["id"]) else "plain",
                   dx={"id": c["id"], "kind": "dx", "prompt": M.p_dx(text), "response": _compact(dx_obj, DX_KEYS)},
                   qt={"id": c["id"], "kind": "qt", "prompt": M.p_qt(text, dx_list), "response": _compact(qt_obj, QT_KEYS)})
    except Exception as e:  # noqa: BLE001 - one bad case must not stop the run
        rec["why"] = f"error: {e!r}"[:300]
    return _done(rec, t0)


def _done(rec, t0):
    rec["seconds"] = round(time.time() - t0, 1)
    rec["fixes"] = sum(1 for x in rec["log"] if x["attempt"] > 0)
    return rec
