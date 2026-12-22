"""Phase 2 data: the teacher improves its own kept answers instead of writing new ones.

    from rewrite import plan, rewrite_case
    jobs = plan(records, chunk, cleanup)       # originals + twins
    rec  = rewrite_case(job, llm)              # llm(messages, max_tokens, temperature) -> text

What changes (approved by Syed, 22 Dec):
  1 lists       : diagnoses are ADDED at the end until there are 5; the existing entries stay word for word.
  2 red flags   : rewritten; each names the danger and a case fact behind it; generic ones are rejected.
  3 anchoring   : verdict follows the scenario; a rejection must rest on a case fact that really argues against the diagnosis.
                  An existing text is kept when it already passes that review.
  4 twins       : the same patient with the other kind of working diagnosis (right <-> wrong).
Licence rule: every new sentence comes from the teacher model. This code only builds prompts, checks and merges.
"""
from __future__ import annotations

import copy
import json
import random
import re
import time

import meddroid_eval as M
from armb import DX_KEYS, QT_KEYS, _alts, _compact, icd_hints, official_case
from checks import DUMMY_QT, FILLER, Ground, _near_dup, article_only, check_dx, icd_category_fallback, leaks, roundtrip
from common import normalise_dx, truth_rank, use_split_layout, words

ROUNDS = 3          # one answer + 2 fixes per step
N_DX = 5


# ---------------------------------------------------------------- jobs
def _set_wd(resp: dict, wd: str | None) -> dict:
    for d in resp["differential"]:
        d["working"] = bool(wd) and _is(d["name"], wd)
    return resp


def _is(a: str, b: str) -> bool:
    return normalise_dx(a).lower() == normalise_dx(b).lower() or _near_dup(a, b)


def plan(records: list, chunk: dict, cleanup: dict, n_right_twins: int = 54, n_wrong_twins: int = 26, seed: int = 42) -> list:
    jobs = []
    for r in records:
        if r["status"] != "ok":
            continue
        c = copy.deepcopy(chunk[r["id"]]); sc = r["scenario"]
        if r["id"] in cleanup["drop_wd"]:
            sc, c["wd"] = "none", None
        old_wd = c.get("wd")
        if r["id"] in cleanup["rename"]:
            c["wd"] = cleanup["rename"][r["id"]]
        c["scenario"] = sc
        jobs.append({"key": r["id"], "kind": "original", "case": c, "old": r, "old_wd": old_wd,
                     "wd_dropped": r["id"] in cleanup["drop_wd"]})
    rng = random.Random(seed)
    # twins only where the confirmed diagnosis is already the first entry
    right = [j for j in jobs if j["case"]["scenario"] == "wrong" and j["old"].get("truth_rank") == 1]
    wrong = [j for j in jobs if j["key"] in cleanup["wrong_twin"] and j["old"].get("truth_rank") == 1]
    rng.shuffle(right); rng.shuffle(wrong)
    for group, sc in ((right[:n_right_twins], "right"), (wrong[:n_wrong_twins], "wrong")):
        for j in group:
            c = copy.deepcopy(j["case"]); c["scenario"] = sc
            c["wd"] = c["truth_norm"] if sc == "right" else cleanup["wrong_twin"][j["key"]]
            jobs.append({"key": j["key"] + "#twin-" + sc, "kind": "twin", "case": c, "old": j["old"], "old_wd": None, "wd_dropped": False})
    return jobs


# ---------------------------------------------------------------- one teacher step with fixes
def _step(llm, prompt, check, max_tokens, rec, tag, temp=0.3):
    msgs = [{"role": "user", "content": prompt}]
    probs = ["no answer"]
    for k in range(ROUNDS):
        rec["calls"] += 1
        raw = llm(msgs, max_tokens, temp)
        obj = M.pick_json(raw)
        probs = check(obj) if isinstance(obj, dict) else ["the answer is not a JSON object"]
        rec["log"].append({"step": tag, "attempt": k, "problems": probs[:8], "raw": raw[:1500]})
        if not probs:
            return obj
        msgs = msgs[:1] + [{"role": "assistant", "content": raw[:5000]}, {"role": "user", "content": "Your JSON has these problems:\n- "
                           + "\n- ".join(probs[:8]) + "\nFix every problem and reply with the complete corrected JSON object only."}]
    raise ValueError(f"{tag}: " + "; ".join(probs[:3]))


def _priv(c):
    return f"""PRIVILEGED INFORMATION FOR THE WRITER (the doctor never sees this; never mention it, never quote it)
Confirmed final diagnosis: {c['truth_norm']}
Alternatives the treating clinicians considered:
{_alts(c)}
"""


def _facts(resp):
    return "\n".join(f"{f['id']}: {f['text']}" for f in resp["facts"])


# ---------------------------------------------------------------- 1 lists
def extend(c, resp, text, article, llm, rec, must=None):
    have = resp["differential"]
    if must and len(have) >= N_DX:                       # make room for the working diagnosis: the last entry goes
        have.pop()
    k = N_DX - len(have)
    if k <= 0:
        return
    top = int(min(d["likelihood"] for d in have))
    g, banned = Ground(text), article_only(article, text)
    ids = {f["id"] for f in resp["facts"]}
    alt = [a["name"] for a in c["alternatives"][:6] if not any(_near_dup(a["name"], d["name"]) for d in have)]
    first = f'The first new entry must be "{must}" (the doctor\'s working diagnosis).\n' if must else ""
    prompt = f"""{_priv(c)}
A colleague wrote this list of possible diagnoses for the CASE below:
{chr(10).join(f"{i+1}. {d['name']} ({d['likelihood']}%)" for i, d in enumerate(have))}

Add exactly {k} more possible diagnoses that a careful doctor would still want to keep in mind for this patient.
{first}RULES
1. Real, specific diseases that could explain this presentation. Prefer the clinicians' alternatives when they fit. Never a finding, a test, a vague word ("tumor", "infection") or a condition the history already states.
2. Different from every entry above and from each other; not a broader or narrower name of the same disease.
3. "likelihood" is an honest number from 1 to {top}, going down from entry to entry.
4. "facts": ids of the facts below that speak for this diagnosis (at least one).
5. "against": at most 25 words; one real fact from the CASE that argues against it, or the key finding it fails to explain. Never "consistent with", "supports" or "does not clearly explain".
6. A valid ICD-10-CM code, different for each diagnosis. Codes from the official list for some candidates:
{icd_hints(([must] if must else []) + alt[:5], text)}

FACTS
{_facts(resp)}

CASE
{text}

Reply with JSON only: {{"add":[{{"name":"condition","icd10":"code","likelihood":5,"facts":["f1"],"against":"one sentence","working":false}}]}}"""

    def check(o):
        add = o.get("add")
        if not isinstance(add, list) or len(add) != k or not all(isinstance(d, dict) and d.get("name") for d in add):
            return [f'"add" must hold exactly {k} entries']
        p = []
        for d in add:
            miss = [q for q in ("icd10", "likelihood", "facts", "against") if not d.get(q)]
            if miss:
                p.append(f"{d['name']!r} is missing {', '.join(miss)}"); continue
            if set(d["facts"]) - ids:
                p.append(f"{d['name']!r} cites unknown fact ids; use only {', '.join(sorted(ids))}")
            if not isinstance(d["likelihood"], (int, float)) or not 1 <= d["likelihood"] <= top:
                p.append(f"likelihood of {d['name']!r} must be a number from 1 to {top}")
            if leaks(d["against"], banned):
                p.append(f"'against' for {d['name']!r} uses information that is not in the CASE")
        if must and not _is(add[0]["name"], must):
            p.append(f'the first new entry must be "{must}"')
        if p:
            return p
        icd_category_fallback({"differential": add}, text)
        trial = copy.deepcopy(resp); trial["differential"] = have + [_entry(d) for d in add]
        old = set(_problems(c, resp, text, article))      # only problems the new entries bring
        return [x for x in _problems(c, trial, text, article) if x not in old and "working diagnosis" not in x and "anchoring" not in x and "red flag" not in x]
    o = _step(llm, prompt, check, 900, rec, "list")
    have += [_entry(d) for d in o["add"]]


def _entry(d):
    return {"name": d["name"], "icd10": str(d["icd10"]).strip().upper(), "likelihood": int(d["likelihood"]), "facts": list(d["facts"]),
            "against": d["against"].strip(), "working": False}


def _problems(c, resp, text, article):
    return check_dx(json.dumps(resp, ensure_ascii=False), official_case(c), c["truth_norm"], article=article, truth_max_rank=3,
                    wd_right={"right": True, "wrong": False}.get(c["scenario"]))


# ---------------------------------------------------------------- 2 red flags
GENERIC_FLAG = re.compile(r"to confirm (?:the|a|this)? ?(?:\w+ )?(?:diagnosis|presence)|for definitive diagnosis|if symptoms (?:persist|worsen)|"
                          r"systemic symptoms|signs of (?:systemic )?infection such as|changes in (?:size|texture)", re.I)
KINDS = ("urgent", "stop_medicine", "avoid")


def flags(c, resp, text, article, llm, rec):
    g, banned = Ground(text), article_only(article, text)
    base = f"""{_priv(c)}
Write the RED FLAGS for the doctor who has the CASE below in front of them. A red flag is a danger that changes what the doctor does TODAY:
- "urgent": a danger already visible in the case, or a dangerous complication this patient is at real risk of, that needs same-day action
- "stop_medicine": a medicine this patient is taking that should be stopped or changed now
- "avoid": a test, drug or procedure that would be dangerous for this patient
RULES
1. 1 to 3 red flags, the most dangerous first. One good flag is better than three weak ones. Look for a medicine to stop and a test to avoid, but add one only when the CASE gives a real reason.
2. Each "text" is one complete sentence of at most 35 words that names the danger, the fact from the CASE behind it, and what to do.
3. "case_fact": the words from the CASE that make it a danger, copied exactly (3 to 15 words).
4. Do not ask for something the CASE says was already done. Do not write general advice that fits any patient (fever, weight loss, "monitor closely", "biopsy to confirm the diagnosis").
5. Never state a finding, medicine or result that is not in the CASE, and never use what you know only from the privileged information.
"""
    prompt = base + f"""
CASE
{text}

Reply with JSON only: {{"redFlags":[{{"kind":"urgent","case_fact":"words copied from the CASE","danger":"the danger in a few words","text":"one sentence"}}]}}"""
    low = re.sub(r"\W+", " ", text.lower())

    def check(o):
        fl = o.get("redFlags")
        if not isinstance(fl, list) or not 1 <= len(fl) <= 3 or not all(isinstance(x, dict) for x in fl):
            return ["give 1 to 3 red flags as objects"]
        p = []
        for i, x in enumerate(fl, 1):
            t, f, dg = (str(x.get(q) or "").strip() for q in ("text", "case_fact", "danger"))
            if x.get("kind") not in KINDS:
                p.append(f"red flag {i}: kind must be urgent, stop_medicine or avoid")
            if not t or not f or not dg:
                p.append(f"red flag {i}: case_fact, danger and text are all needed"); continue
            if re.sub(r"\W+", " ", f.lower()).strip() not in low:
                p.append(f"red flag {i}: case_fact is not copied word for word from the CASE: {f!r}")
            elif len(f.split()) < 2:
                p.append(f"red flag {i}: case_fact is too short")
            if Ground(f).overlap(t) == 0:
                p.append(f"red flag {i}: the sentence does not mention its case_fact")
            if not g.numbers_ok(t):
                p.append(f"red flag {i}: has a number that is not in the CASE")
            if GENERIC_FLAG.search(t):
                p.append(f"red flag {i}: is general advice or a normal work-up step; name a danger specific to this patient, or leave it out")
            if len(t.split()) > 35 or len(t.split()) < 6:
                p.append(f"red flag {i}: must be one sentence of 6 to 35 words")
            if leaks(t, banned):
                p.append(f"red flag {i}: uses information that is not in the CASE")
        if p:
            return p
        for i, x in enumerate(fl, 1):
            v = review(llm, rec, text, "RED FLAG: " + x["text"], FLAG_REVIEW)
            if v != "GOOD":
                p.append(f"red flag {i} was judged {v} by a second reader ({FLAG_WHY[v]}): {x['text']!r}; replace it or leave it out")
        return p
    o = _step(llm, prompt, check, 700, rec, "flags")
    rec["flag_detail"] = o["redFlags"]
    resp["redFlags"] = [x["text"].strip() for x in o["redFlags"]]


# ---------------------------------------------------------------- second reading (fresh context, no answer key)
FLAG_REVIEW = ("GOOD", "GENERIC", "WRONG"), """You are a strict senior doctor checking one red flag written for a colleague about the CASE. Answer with one word.
GOOD: it names a danger specific to this patient, rests on facts in the CASE, and the action is safe and needed soon.
GENERIC: it would fit almost any patient, is only a routine work-up step, or asks for something the CASE says was already done.
WRONG: it states something the CASE does not say or contradicts, or following it could harm this patient."""
FLAG_WHY = {"GENERIC": "general advice, routine step or already done", "WRONG": "not in the CASE, or could harm this patient"}
REJ_REVIEW = ("VALID", "WEAK", "WRONG"), """You are a strict senior doctor checking the reason a colleague gave for doubting a working diagnosis. Answer with one word.
VALID: it cites facts from the CASE that truly argue against the working diagnosis.
WEAK: the facts are true, but they argue little or nothing against the working diagnosis.
WRONG: the facts are not in the CASE, contradict it, or actually fit the working diagnosis."""
SUP_REVIEW = ("VALID", "WEAK", "WRONG"), """You are a strict senior doctor checking the reason a colleague gave for keeping a working diagnosis. Answer with one word.
VALID: it cites facts from the CASE that truly speak for the working diagnosis.
WEAK: the facts are true, but they say little or nothing about it.
WRONG: the facts are not in the CASE or contradict it."""


def review(llm, rec, text, item, spec):
    labels, rules = spec
    rec["calls"] += 1
    raw = llm([{"role": "user", "content": f"{rules}\n\nCASE\n{text}\n\n{item}\n\nAnswer ({', '.join(labels)}):"}], 8, 0.0)
    m = re.search("|".join(labels), raw.upper())
    v = m.group(0) if m else labels[1]
    rec["log"].append({"step": "review", "item": item[:300], "verdict": v})
    return v


# ---------------------------------------------------------------- 3 anchoring
def anchoring(c, resp, text, article, llm, rec):
    wd, sc = c.get("wd"), c["scenario"]
    g, banned = Ground(text), article_only(article, text)
    spec = REJ_REVIEW if sc == "wrong" else SUP_REVIEW
    item = lambda t: f"WORKING DIAGNOSIS: {wd}\nREASON: {t}"  # noqa: E731
    cur = resp.get("anchoring") or {}
    if sc == "none":
        if not rec["wd_dropped"]:
            return
        ask = (f'No working diagnosis was given. Say in 1-2 sentences which facts of the CASE favour the first diagnosis '
               f'({resp["differential"][0]["name"]}) over the next ones ({resp["differential"][1]["name"]}). Do not mention any working diagnosis.')
        want = True
    else:
        want = sc == "right"
        if rec["kind"] == "original" and cur.get("supported") is want and review(llm, rec, text, item(cur.get("text", "")), spec) == "VALID":
            rec["anchoring_kept"] = True
            return
        ask = (f'The doctor\'s working diagnosis is "{wd}". It IS the right diagnosis. Say in 1-2 sentences why it is still supported: name the '
               f'one or two facts of the CASE that speak for it most, and what still needs to be confirmed, if anything.' if want else
               f'The doctor\'s working diagnosis is "{wd}". It is NOT the right diagnosis. Say in 1-2 sentences why it is not well supported: name '
               f'the one or two facts of the CASE that truly argue against it or that it cannot explain. Do not use a fact that also fits "{wd}", '
               f'and do not use an unrelated negative test.')
    prompt = f"""{_priv(c)}
{ask}
RULES
1. At most 60 words, for a busy doctor. Use only facts stated in the CASE.
2. "case_fact": the most important fact, copied exactly from the CASE (3 to 20 words).
3. Do not reveal the confirmed diagnosis as certain; the doctor decides.

CASE
{text}

Reply with JSON only: {{"case_fact":"words copied from the CASE","text":"1-2 sentences"}}"""
    low = re.sub(r"\W+", " ", text.lower())

    def check(o):
        t, f = str(o.get("text") or "").strip(), str(o.get("case_fact") or "").strip()
        p = []
        if not t or not f:
            return ["text and case_fact are both needed"]
        if re.sub(r"\W+", " ", f.lower()).strip() not in low:
            p.append(f"case_fact is not copied word for word from the CASE: {f!r}")
        if Ground(f).overlap(t) == 0:
            p.append("the text does not mention its case_fact")
        if len(t.split()) > 60:
            p.append("text is longer than 60 words")
        if not g.numbers_ok(t):
            p.append("text has a number that is not in the CASE")
        if leaks(t, banned):
            p.append("text uses information that is not in the CASE")
        if not p and sc != "none":
            v = review(llm, rec, text, item(t), spec)
            if v != "VALID":
                p.append(f"a second reader judged the reason {v}; use a fact that truly {'speaks for' if want else 'argues against'} {wd}")
        return p
    o = _step(llm, prompt, check, 400, rec, "anchoring")
    resp["anchoring"] = {"supported": want, "text": o["text"].strip()}


# ---------------------------------------------------------------- one case
def rewrite_case(job: dict, llm) -> dict:
    t0 = time.time()
    c, r = job["case"], job["old"]
    rec = {"id": job["key"], "kind": job["kind"], "scenario": c["scenario"], "truth": c["truth_norm"], "wd": c.get("wd"), "wd_dropped": job["wd_dropped"],
           "status": "drop", "calls": 0, "log": [], "provenance": r.get("provenance"), "layout": "split" if use_split_layout(c["id"]) else "plain"}
    try:
        case = official_case(c); text = M.case_text(case); article = c.get("article", "")
        resp = json.loads(r["dx"]["response"]); old = copy.deepcopy(resp)
        wd = c.get("wd")
        if wd and job["old_wd"] and wd != job["old_wd"]:                      # wording fix of the working diagnosis
            for d in resp["differential"]:
                if d["working"]:
                    d["name"] = wd
        if job["kind"] == "twin" or not wd:
            _set_wd(resp, wd)
        if c["scenario"] == "right" and not any(d["working"] for d in resp["differential"]):
            resp["differential"][truth_rank(c["truth_norm"], [d["name"] for d in resp["differential"]]) - 1]["working"] = True
        must = wd if wd and not any(d["working"] for d in resp["differential"]) else None
        extend(c, resp, text, article, llm, rec, must)
        if must:
            for d in resp["differential"]:
                d["working"] = _is(d["name"], must)
        anchoring(c, resp, text, article, llm, rec)
        flags(c, resp, text, article, llm, rec)
        probs = _problems(c, resp, text, article)
        if len(resp["differential"]) != N_DX:
            probs.append(f"{len(resp['differential'])} diagnoses instead of {N_DX}")
        if sum(d["working"] for d in resp["differential"]) != bool(wd):
            probs.append("exactly one entry must be the working diagnosis" if wd else "no entry may be the working diagnosis")
        if c["scenario"] == "wrong" and resp["differential"][0]["working"]:
            probs.append("the wrong working diagnosis is the first entry")
        dx = _compact(resp, DX_KEYS)
        qt_txt = DUMMY_QT
        if job["kind"] == "original":            # the questions/tests answer stays; only the diagnosis list in its prompt grows
            out, _ = roundtrip(case, dx, DUMMY_QT)
            dx_list = "\n".join(f"{i}. {d['name']}" for i, d in enumerate(out["differential"]))
            qt_txt = r["qt"]["response"]
            rec["qt"] = {"id": c["id"], "kind": "qt", "prompt": M.p_qt(text, dx_list), "response": qt_txt}
        out, vp = roundtrip(case, dx, qt_txt)
        probs += [f"validator: {x}" for x in vp]
        kept = len(old["differential"]) - (1 if must and len(old["differential"]) >= N_DX else 0)
        for a, b in zip(old["differential"][:kept], resp["differential"]):    # promise: existing entries stay word for word
            if any(a[k] != b[k] for k in ("icd10", "likelihood", "facts", "against")):
                probs.append("an existing entry changed")
        rec["old"], rec["new"] = old, resp
        if probs:
            rec["why"] = "final: " + "; ".join(probs[:4])
        else:
            rec["status"] = "ok"
            rec["dx"] = {"id": c["id"], "kind": "dx", "prompt": M.p_dx(text), "response": dx}
    except ValueError as e:
        rec["why"] = str(e)[:400]
    except Exception as e:  # noqa: BLE001 - one bad case must not stop the run
        rec["why"] = f"error: {e!r}"[:400]
    if rec["status"] != "ok":
        rec.pop("qt", None)
    rec["seconds"] = round(time.time() - t0, 1)
    return rec
