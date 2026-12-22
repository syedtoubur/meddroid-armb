"""Phase 2 data: the teacher improves its own kept answers instead of writing new ones.

    from rewrite import plan, rewrite_case
    jobs = plan(records, chunk, cleanup)       # originals + twins
    rec  = rewrite_case(job, llm)              # llm(messages, max_tokens, temperature) -> text

What changes (approved by Syed, 22 Dec):
  1 lists       : diagnoses are ADDED at the end until there are 5; the existing entries stay word for word.
  2 red flags   : rewritten; each names the danger and a case fact behind it; generic ones are rejected.
  1b            : an old entry that is only a broader/narrower name of a better-ranked one is taken out first.
  3 anchoring   : null when the doctor gave no working diagnosis (host, 4 Dec). Otherwise the verdict follows the scenario; a rejection must rest on a case fact that really argues against the diagnosis.
                  An existing text is kept when it already passes that review.
  2b codes      : every code, old and new, is checked with the official index; the teacher picks among official entries. When no
                  full code fits it picks the 3-character category, so a rare disease is never lost because of its code.
  5 repair      : what the final checks (or a reviewer) refuse is repaired one part at a time; everything else stays as it is.
  4 twins       : the same patient with the other kind of working diagnosis (right <-> wrong).
Licence rule: every new sentence comes from the teacher model. This code only builds prompts, checks and merges.
"""
from __future__ import annotations

import copy
import json
import random
import re
import time

import icdlook
import meddroid_eval as M
import resolver
from armb import DX_KEYS, _compact, official_case
from checks import DUMMY_QT, FILLER, Ground, _near_dup, article_only, check_dx, leaks, roundtrip, same_disease
from common import normalise_dx, truth_rank, use_split_layout

ROUNDS = 3          # one answer + 2 fixes per step
LIST_ROUNDS = 5     # good new entries are kept, only the missing ones are asked for again
N_DX = 5
REPAIRS = 2         # repair rounds after the first complete answer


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
Alternatives the treating clinicians considered: {"; ".join(a["name"] for a in c["alternatives"][:6])}
"""


def _facts(resp):
    return "\n".join(f"{f['id']}: {f['text']}" for f in resp["facts"])


# ---------------------------------------------------------------- codes
_PICKS = {}         # (diagnosis name, patient) -> code


def _ask_code(llm, rec, name, cc, opts, what):
    if not opts:
        return None
    rec["calls"] += 1
    raw = llm([{"role": "user", "content": f"Patient: {cc}\nDiagnosis being considered: \"{name}\"\nWhich {what} is right for this diagnosis in this patient? The disease must be the same and the organ must fit.\n"
                + "\n".join(f"{k}: {t}" for k, t in opts) + "\nPICK ONE: reply with the code only. Reply NONE if every entry is a different condition."}], 12, 0.0)
    return next((k for k, _ in sorted(opts, key=lambda o: -len(o[0])) if re.search(rf"(?<![\w.]){re.escape(k)}(?![\w.])", raw.upper())), None)


def settle_code(c, d, text, llm, rec) -> bool:
    """Make sure d["icd10"] is an official code for d["name"]. True when it is settled (kept, changed or shortened to a category)."""
    b, name, old = icdlook.book(), d["name"], str(d.get("icd10") or "").strip().upper()
    ok = rec["_code_ok"]
    if (name, old) in ok:
        return True
    named = b.named(name, text)
    if b.allowed(old or "R", text) and resolver.valid(old) and (b.confirmed(name, old, text) or (any(k[:3] == old[:3] for k, _ in named) and resolver.check(name, old, text)[0])):
        ok.add((name, old)); rec["codes"].append((name, old, old, "official")); return True
    first = b.options(name, text, 1)
    nk, fk = set(icdlook.key(name)), set(icdlook.key(first[0][1])) if first else set()
    if first and first[0][0] == b.short(old) and nk <= fk and len(fk - nk) <= 1 and resolver.check(name, old, text)[0]:      # word check and index search agree
        ok.add((name, old)); rec["codes"].append((name, old, old, "official")); return True
    ck = (" ".join(icdlook.key(name)), c["id"])         # the same patient's twin gets the same code
    if ck not in _PICKS:
        cc = c["hx"][:500]; opts = [(k, b.label(k, t)) for k, t in b.options(name, text, 8)]
        s = b.short(old)
        if s and b.allowed(s, text) and s not in dict(opts):
            opts.append((s, b.title[s]))
        new, how = _ask_code(llm, rec, name, cc, opts, "official ICD-10 entry"), "picked"
        if not new:                                   # no full code: a correct category earns partial credit, a wrong full code less
            cat = list(dict.fromkeys(k[:3] for k, _ in b.options(name, text, 14) + opts))
            new, how = _ask_code(llm, rec, name, cc, [(k, b.title[k]) for k in cat], "3-character ICD-10 group"), "category"
        if not new:
            rec["calls"] += 1
            m = re.search(r"\b[A-Z]\d[0-9A-Z]\b", llm([{"role": "user", "content": f"Patient: {cc}\nWhich 3-character ICD-10 category would you use for the diagnosis \"{name}\"? Reply with the 3 characters only."}], 8, 0.0).upper())
            k = m.group(0) if m else ""
            if k in b.title and b.allowed(k, text) and _code_fits(llm, rec, {"name": name, "icd10": k}):
                new, how = k, "own category"
        _PICKS[ck] = (new, how)
    new, how = _PICKS[ck]
    if not new:
        rec["codes"].append((name, old, "", "unsettled")); return False
    d["icd10"] = new; ok.add((name, new)); rec["codes"].append((name, old, new, "kept" if new == old else how))
    return True


def recode(c, resp, text, llm, rec, touched) -> None:
    for d in resp["differential"]:
        before = d["icd10"]
        if settle_code(c, d, text, llm, rec) and d["icd10"] != before:
            touched.setdefault(id(d), set()).add("icd10")


def _hints(names, text) -> str:
    b = icdlook.book()
    return "\n".join(f"- {n}: " + "; ".join(f"{k} {t}" for k, t in b.options(n, text, 3)) for n in dict.fromkeys(x for x in names if x)) or "- (no close match; give your best code)"


# ---------------------------------------------------------------- 1 lists
def _protected(c, d) -> bool:
    """The working and the confirmed diagnosis always stay in the list."""
    return bool(d["working"] or normalise_dx(d["name"]).lower() == normalise_dx(c["truth_norm"]).lower() or (c.get("wd") and _is(d["name"], c["wd"])))


def _repeats(c, diff) -> list:
    """Positions of entries that only repeat another entry in broader or narrower words (the worse-ranked one, or the
    one that is not protected). Two protected entries are left alone."""
    out = set()
    for i in range(len(diff)):
        for j in range(i):
            if i in out or j in out or not same_disease(diff[i]["name"], diff[j]["name"]):
                continue
            free = [k for k in (i, j) if not _protected(c, diff[k])]
            if free:
                out.add(free[0])
    return sorted(out, reverse=True)


def drop_repeats(c, resp, qt) -> list:
    """Take those entries out of the old answer; the list step then adds different diseases. The question effects point at
    list numbers, so they are renumbered in qt (the parsed questions/tests answer, None for twins). Returns the names."""
    gone = []
    for i in _repeats(c, resp["differential"]):
        gone.append(resp["differential"].pop(i)["name"])
        _renumber(qt, lambda n: None if n == i else n - (n > i))
    return gone


def _renumber(qt, new):
    """Question effects point at list numbers: apply new(old number) -> new number, or None when the entry is gone."""
    for q in (qt or {}).get("questions", []):
        for k, m in q["effects"].items():
            q["effects"][k] = {str(new(int(n))): v for n, v in m.items() if new(int(n)) is not None}


def extend(c, resp, text, article, llm, rec, must=None):
    have = resp["differential"]
    if must and len(have) >= N_DX:                       # make room for the working diagnosis: the last entry goes
        have.pop()
    g_ids = {f["id"] for f in resp["facts"]}
    banned = article_only(article, text)
    refused = []
    for attempt in range(LIST_ROUNDS):
        k = N_DX - len(have)
        if k <= 0:
            return
        top = int(min(d["likelihood"] for d in have))
        alt = [a["name"] for a in c["alternatives"][:6] if not any(_near_dup(a["name"], d["name"]) for d in have)]
        hint_names = ([must] if must else []) + [n for n, _ in refused[-3:]] + alt[:5]
        first = f'The first new entry must be "{must}" (the doctor\'s working diagnosis).\n' if must else ""
        ref = ("\nThese earlier suggestions were refused; correct the problem or choose another diagnosis:\n"
               + "\n".join(f"- {n}: {w}" for n, w in refused[-4:]) + "\n") if refused else ""
        prompt = f"""{_priv(c)}
A colleague wrote this list of possible diagnoses for the CASE below:
{chr(10).join(f"{i+1}. {d['name']} ({d['likelihood']}%)" for i, d in enumerate(have))}

Add exactly {k} more possible diagnoses that a careful doctor would still want to keep in mind for this patient.
{first}{ref}RULES
1. Real, specific diseases that could explain this presentation. Prefer the clinicians' alternatives when they fit. Never a finding, a test, a vague word ("tumor", "infection") or a condition the history already states.
2. Different from every entry above and from each other; not a broader or narrower name of the same disease.
3. "likelihood" is an honest number from 1 to {top}, going down from entry to entry.
4. "facts": ids of the facts below that speak for this diagnosis (at least one).
5. "against": at most 25 words, in your own words; one real fact from the CASE that argues against it, or the key finding it fails to explain. Use the words and numbers of the CASE for that fact. Never "consistent with", "supports" or "does not clearly explain".
6. A valid ICD-10-CM code, different for each diagnosis. If unsure of the full code, give the 3-character category. Closest official entries for some candidates:
{_hints(hint_names, text)}

FACTS
{_facts(resp)}

CASE
{text}

Reply with JSON only: {{"add":[{{"name":"condition","icd10":"code","likelihood":5,"facts":["f1"],"against":"one sentence","working":false}}]}}"""
        rec["calls"] += 1
        raw = llm([{"role": "user", "content": prompt}], 900, 0.3 + 0.1 * attempt)
        o = M.pick_json(raw)
        add = [d for d in (o.get("add") if isinstance(o, dict) and isinstance(o.get("add"), list) else []) if isinstance(d, dict) and d.get("name")]
        took, seen = [], len(refused)
        for d in add[:k]:
            why = ""
            miss = [q for q in ("icd10", "likelihood", "facts", "against") if not d.get(q)]
            if miss:
                why = "missing " + ", ".join(miss)
            elif not isinstance(d["facts"], list) or set(map(str, d["facts"])) - g_ids:
                why = "cites unknown fact ids"
            elif not isinstance(d["likelihood"], (int, float)) or d["likelihood"] < 1:
                why = "likelihood must be a number"
            elif not must and any(same_disease(d["name"], x["name"]) for x in have):
                why = "is only a broader or narrower name of a diagnosis already in the list; choose a different disease"
            elif any(same_disease(d["name"], x) for x in rec.get("banned_names", [])):
                why = "was already refused for this patient; choose a different disease"
            elif must and not _is(d["name"], must):
                why = f'the first new entry must be "{must}"'
            elif leaks(d["against"], banned):
                why = "'against' repeats a phrase that is not in the CASE; write it in your own words from the CASE"
            else:
                e = _entry(d); e["likelihood"] = min(e["likelihood"], int(min(x["likelihood"] for x in have)))
                if not M.ICD10.match(e["icd10"]):
                    e["icd10"] = "R69"                            # not even a code: a placeholder until it is settled
                rec["_code_ok"].add((e["name"], e["icd10"]))      # the code is settled below, after the medical checks
                trial = copy.deepcopy(resp); trial["differential"] = have + [e]
                old = set(_problems(c, resp, text, article, rec))
                bad = [x for x in _problems(c, trial, text, article, rec) if x not in old and "working diagnosis" not in x and "anchoring" not in x and "red flag" not in x]
                if bad:
                    why = "; ".join(bad[:2])
                rec["_code_ok"].discard((e["name"], e["icd10"]))
                if not why and not settle_code(c, e, text, llm, rec):
                    why = "no official ICD-10 category fits this name; name the disease more precisely or choose another"
                if not why:
                    have.append(e); took.append(e["name"]); must = None
            if why:
                refused.append((d["name"], why))
                if must:
                    break
        rec["log"].append({"step": "list", "attempt": attempt, "took": took, "problems": [w for _, w in refused[seen:]], "names": [n for n, _ in refused[seen:]], "raw": raw[:800]})
    if len(have) < N_DX - 1 or must:
        raise ValueError(f"list: only {len(have)} diagnoses; last problem {refused[-1] if refused else None}")


def _code_fits(llm, rec, e):
    rec["calls"] += 1
    raw = llm([{"role": "user", "content": f"ICD-10 code {e['icd10']} means: {icdlook.book().title.get(e['icd10'], resolver.desc(e['icd10']))}.\nCould this code, or its general group, be used for the diagnosis \"{e['name']}\"? Answer YES or NO."}], 8, 0.0)
    return raw.strip().upper().startswith("YES")


def _entry(d):
    return {"name": d["name"], "icd10": str(d["icd10"]).strip().upper(), "likelihood": int(d["likelihood"]), "facts": list(d["facts"]),
            "against": d["against"].strip(), "working": False}


def _problems(c, resp, text, article, rec):
    return check_dx(json.dumps(resp, ensure_ascii=False), official_case(c), c["truth_norm"], article=article, truth_max_rank=3,
                    wd_right={"right": True, "wrong": False}.get(c["scenario"]), null_anchor=True, code_ok=rec["_code_ok"], anchor_overlap=0.25)      # its fact is copied from the case and a reviewer reads it


# ---------------------------------------------------------------- 2 red flags
GENERIC_FLAG = re.compile(r"to confirm (?:the|a|this)? ?(?:\w+ )?(?:diagnosis|presence)|for definitive diagnosis|if symptoms (?:persist|worsen)|"
                          r"systemic symptoms|signs of (?:systemic )?infection such as|changes in (?:size|texture)", re.I)
KINDS = ("urgent", "stop_medicine", "avoid")
SECOND_LOOK = """Look once more, point by point, before saying there is none:
- a vital sign or lab value that is dangerous by itself (potassium, sodium, calcium, glucose, hemoglobin, platelets, kidney, thyroid, oxygen, blood pressure)
- threatened sight, airway, breathing, brain, spinal cord, bowel, kidney or limb
- a dangerous complication that the most likely diseases can cause in this patient soon
- pregnancy, a small child, weak immunity, blood thinners, allergy
- a medicine, test or planned procedure that is risky for this patient
If one of these is real for this patient, give it in the same JSON format. If not, reply with an empty list. JSON only."""


def flags(c, resp, text, article, llm, rec, keep=(), why=()):
    """keep: accepted red flags that stay (repair); why: what was refused before and the reason."""
    g, banned = Ground(text), article_only(article, text)
    names = "; ".join(d["name"] for d in resp["differential"][:3])
    base = f"""Write the RED FLAGS for the doctor who has the CASE below in front of them. A red flag is a danger that changes what the doctor does TODAY:
- "urgent": a danger already visible in the case, or a dangerous complication this patient is at real risk of, that needs same-day action
- "stop_medicine": a medicine this patient is taking that should be stopped or changed now
- "avoid": a test, drug or procedure that would be dangerous for this patient
RULES
1. 0 to 3 red flags, the most dangerous first. Check the vital signs, every abnormal lab value, the imaging, the medicines and the planned procedures. One good flag is better than three weak ones; if there is truly no such danger, give an empty list. Look for a medicine to stop and a test to avoid, but add one only when the CASE gives a real reason.
2. Each "text" is one complete sentence of at most 35 words that names the danger, the fact from the CASE behind it, and what to do.
3. "case_fact": the words from the CASE that make it a danger, copied exactly (3 to 15 words).
4. If one of the likely diseases can kill or maim within days (for example necrotizing infection, torsion, meningitis, major bleeding), that is a red flag even when treatment has begun: say what must not be delayed.
5. Do not ask for something the CASE says was already done. Do not write general advice that fits any patient (fever, weight loss, "monitor closely", "biopsy to confirm the diagnosis").
6. Never state a finding, medicine or result that is not in the CASE.
Diagnoses being considered: {names}
"""
    told = ("ALREADY ACCEPTED (do not repeat): " + " | ".join(x["text"] for x in keep) + "\n" if keep else "") + _refused(why)
    prompt = base + f"""
{told}CASE
{text}

Reply with JSON only: {{"redFlags":[{{"kind":"urgent","case_fact":"words copied from the CASE","danger":"the danger in a few words","text":"one sentence"}}]}}"""
    low = re.sub(r"\W+", " ", text.lower())

    good, start = list(keep), len(keep)
    by_reviewer = any("independent reviewer" in w for w in why)
    rec.pop("none_confirmed", None)

    def one(x):
        t, f, dg = (str(x.get(q) or "").strip() for q in ("text", "case_fact", "danger"))
        if x.get("kind") not in KINDS:
            return "kind must be urgent, stop_medicine or avoid"
        if not t or not f or not dg:
            return "case_fact, danger and text are all needed"
        if not _copied(f, low, g):
            return f"case_fact is not copied from the CASE: {f!r}"
        if Ground(f).overlap(t) == 0 and not set(re.findall(r"\d+(?:\.\d+)?", f)) & set(re.findall(r"\d+(?:\.\d+)?", t)):
            return "the sentence does not mention its case_fact"
        if not g.numbers_ok(t):
            return "has a number that is not in the CASE"
        if GENERIC_FLAG.search(t):
            return "is general advice or a normal work-up step"
        if not 6 <= len(t.split()) <= 35:
            return "must be one sentence of 6 to 35 words"
        if leaks(t, banned):
            return "uses information that is not in the CASE"
        if any(_near_dup(t, y["text"]) or _near_dup(f, y["case_fact"]) or f.lower() == y["case_fact"].lower() for y in good):
            return "repeats an earlier red flag"
        if by_reviewer:                          # the independent reviewer asked for it and reads the result; the teacher's own vote wrongly refused true dangers
            return ""
        votes = [review(llm, rec, text, "RED FLAG: " + t, FLAG_REVIEW, 0.0 if i == 0 else 0.7, i) for i in range(3)]
        if votes.count("GOOD") >= (2 if x["kind"] == "urgent" else 3):
            return ""
        v = "WRONG" if "WRONG" in votes else "GENERIC"
        return f"was judged {v} by a second reader ({FLAG_WHY[v]})"

    msgs = [{"role": "user", "content": prompt}]
    for k in range(ROUNDS):
        rec["calls"] += 1
        raw = llm(msgs, 700, 0.3)
        o = M.pick_json(raw)
        fl = [x for x in o["redFlags"] if isinstance(x, dict)][:3] if isinstance(o, dict) and isinstance(o.get("redFlags"), list) else None
        probs = []
        if fl is None:
            probs = ['reply with {"redFlags":[...]}']
        for x in fl or []:
            if len(good) < 3 and not any(x.get("text") == y["text"] for y in good):
                w = one(x)
                if w:
                    probs.append(f"{str(x.get('text'))!r} {w}")
                else:
                    good.append(x)
        rec["log"].append({"step": "flags", "attempt": k, "problems": probs, "raw": raw[:1200]})
        if len(good) > start or (keep and fl == []):
            break
        if fl == []:                               # "none" counts only when a second, guided look finds nothing either
            if rec.get("none_confirmed") is not None:
                rec["none_confirmed"] = True
                break
            rec["none_confirmed"] = False
            msgs = msgs[:1] + [{"role": "assistant", "content": raw[:500]}, {"role": "user", "content": SECOND_LOOK}]
            continue
        msgs = msgs[:1] + [{"role": "assistant", "content": raw[:3000]}, {"role": "user", "content": "These red flags were refused:\n- " + "\n- ".join(probs)
                           + "\nLook again for a real danger in the CASE. If there is none, reply with an empty list. JSON only."}]
    rec["flag_detail"] = good
    rec["none_after_refusals"] = not good and not rec.get("none_confirmed")     # "none" only because every try was refused
    resp["redFlags"] = [x["text"].strip() for x in good] or ["none"]      # "none" is the official wording for no red flag


def _copied(f, low, g):
    """The quoted fact is in the case: word for word, or with only small differences (joined pieces, a dropped word)."""
    n = re.sub(r"\W+", " ", f.lower()).strip()
    return len(n.split()) >= 2 and (n in low or g.fact_ok(f, 0.9))


# ---------------------------------------------------------------- second reading (fresh context, no answer key)
FLAG_REVIEW = ("GOOD", "GENERIC", "WRONG"), """You are a senior doctor checking one red flag written for a colleague about the CASE. Answer with one word.
GOOD: it is true for this patient, and a careful doctor would want to be told about it now. This includes a dangerous lab value or vital sign, threatened sight, airway, organ or limb, an obstruction, serious bleeding or infection risk, a dangerous complication of the likely disease, or a medicine or procedure that is risky for this patient. It is still GOOD if the danger is already obvious from the CASE.
GENERIC: it names no particular danger, or the same sentence would fit almost any patient, or it can safely wait for weeks.
WRONG: it states something the CASE does not say or contradicts, asks for something already done, or following it could harm this patient."""
FLAG_WHY = {"GENERIC": "no particular danger for this patient, or it can wait", "WRONG": "not in the CASE, already done, or could harm this patient"}
REJ_REVIEW = ("VALID", "WEAK", "WRONG"), """You are a strict senior doctor checking the reason a colleague gave for doubting a working diagnosis. Answer with one word.
VALID: it cites facts from the CASE that truly argue against the working diagnosis.
WEAK: the facts are true, but they argue little or nothing against the working diagnosis.
WRONG: the facts are not in the CASE, contradict it, or actually fit the working diagnosis."""
SUP_REVIEW = ("VALID", "WEAK", "WRONG"), """You are a strict senior doctor checking the reason a colleague gave for keeping a working diagnosis. Answer with one word.
VALID: it cites facts from the CASE that truly speak for the working diagnosis.
WEAK: the facts are true, but they say little or nothing about it.
WRONG: the facts are not in the CASE or contradict it."""


def review(llm, rec, text, item, spec, temp=0.0, vote=0):
    labels, rules = spec
    rec["calls"] += 1
    raw = llm([{"role": "user", "content": f"{rules}\n\nCASE\n{text}\n\n{item}\n\nAnswer ({', '.join(labels)}):" + " " * vote}], 8, temp)
    m = re.search("|".join(labels), raw.upper())
    v = m.group(0) if m else labels[1]
    rec["log"].append({"step": "review", "item": item[:300], "verdict": v})
    return v


# ---------------------------------------------------------------- 3 anchoring
def anchoring(c, resp, text, article, llm, rec, why=()):
    wd, sc = c.get("wd"), c["scenario"]
    g, banned = Ground(text), article_only(article, text)
    spec = REJ_REVIEW if sc == "wrong" else SUP_REVIEW
    item = lambda t: f"WORKING DIAGNOSIS: {wd}\nREASON: {t}"  # noqa: E731
    cur = resp.get("anchoring") or {}
    if sc == "none":
        resp["anchoring"] = None                 # nothing to check: the official answer is null
        return
    else:
        want = sc == "right"
        if not why and rec["kind"] == "original" and cur.get("supported") is want and review(llm, rec, text, item(cur.get("text", "")), spec) in (("VALID", "WEAK") if want else ("VALID",)):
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
{_refused(why)}
CASE
{text}

Reply with JSON only: {{"case_fact":"words copied from the CASE","text":"1-2 sentences"}}"""
    low = re.sub(r"\W+", " ", text.lower())

    def check(o):
        t, f = str(o.get("text") or "").strip(), str(o.get("case_fact") or "").strip()
        p = []
        if not t or not f:
            return ["text and case_fact are both needed"]
        if not _copied(f, low, g):
            p.append(f"case_fact is not in the CASE: {f!r}; copy it from the CASE below, not from anywhere else")
        if Ground(f).overlap(t) == 0:
            p.append("the text does not mention its case_fact")
        if len(t.split()) > 60:
            p.append("text is longer than 60 words")
        if not g.numbers_ok(t):
            p.append("text has a number that is not in the CASE")
        if leaks(t, banned):
            p.append("text uses information that is not in the CASE")
        trial = copy.deepcopy(resp); trial["anchoring"] = {"supported": want, "text": t}
        p += [x for x in _problems(c, trial, text, article, rec) if x.startswith("anchoring")]
        if not p:
            v = review(llm, rec, text, item(t), spec)
            if v == "WRONG" or (v == "WEAK" and not want):
                p.append(f"a second reader judged the reason {v}; use a fact that truly {'speaks for' if want else 'argues against'} {wd}")
        return p
    o = _step(llm, prompt, check, 400, rec, "anchoring")
    resp["anchoring"] = {"supported": want, "text": o["text"].strip()}


# ---------------------------------------------------------------- 5 targeted repair
def _refused(why) -> str:
    return "AN EARLIER VERSION WAS REFUSED, avoid the same mistake:\n" + "\n".join(f"- {w}" for w in why) + "\n" if why else ""


KIND = [("against", r"^'against' for "), ("code", r"^ICD-10 for |uses the same ICD-10 code"), ("order", r"^the (?:wrong|right) working diagnosis is"),
        ("entry", r"duplicates |repeats another entry|^name |is a condition already known|cites no facts"), ("anchoring", r"^anchoring"),
        ("flags", r"red ?flag"), ("facts", r"^fact f"), ("list", r"diagnoses instead of|^list:")]


def classify(problem: str) -> tuple:
    """A problem sentence -> (part of the answer, diagnosis or red-flag number it is about)."""
    part = next((k for k, pat in KIND if re.search(pat, problem, re.I)), "other")
    if part == "flags":
        m = re.search(r"red flag (\d)", problem)
        return part, int(m.group(1)) - 1 if m else None
    m = re.search(r"""(?:^| )(["'])((?:(?!\1(?: |$|:|;)).)+)\1""", re.sub(r"^'against' for ", "", problem))
    return part, m.group(2) if m and part in ("against", "code", "entry") else None


def _fix_against(c, resp, e, why, text, article, llm, rec):
    prompt = f"""{_priv(c)}
In a list of possible diagnoses for the CASE below, one sentence was refused: the argument AGAINST "{e['name']}".
{_refused(why)}
Write a better sentence: at most 25 words, in your own words; one real fact from the CASE that argues against "{e['name']}", or the key finding it fails to explain. Use the words and numbers of the CASE for that fact. Never "consistent with", "supports" or "does not clearly explain".

CASE
{text}

Reply with JSON only: {{"against":"one sentence"}}"""

    def check(o):
        t = str(o.get("against") or "").strip()
        trial = copy.deepcopy(resp); trial["differential"][resp["differential"].index(e)]["against"] = t
        return [x for x in _problems(c, trial, text, article, rec) if classify(x) == ("against", e["name"])] if t else ["against is empty"]
    e["against"] = _step(llm, prompt, check, 200, rec, "repair-against")["against"].strip()


def repair(c, resp, qt, issues, text, article, llm, rec, touched) -> None:
    """issues: [(part, target, reason)] from the final checks or from a reviewer. Changes only the parts named there.
    touched: {id(entry): fields} that may differ from the old answer because they were repaired on purpose."""
    diff, by = resp["differential"], {}
    for part, target, why in issues:
        by.setdefault((part, target), []).append(why)
    gone = {t for (p, t) in by if p == "entry"}
    for (part, target), why in by.items():
        if part != "entry" and target is not None and target in gone:
            continue                             # the whole entry goes anyway
        e = next((d for d in diff if d["name"] == target), None)
        if part == "against" and e:
            _fix_against(c, resp, e, why, text, article, llm, rec); touched.setdefault(id(e), set()).add("against")
        elif part == "code" and e:
            rec["_code_ok"].discard((e["name"], e["icd10"]))
            if not settle_code(c, e, text, llm, rec):
                if _protected(c, e):
                    raise ValueError(f"code: no official category fits {target!r}")
                i = diff.index(e); diff.pop(i); _renumber(qt, lambda n, i=i: None if n == i else n - (n > i)); gone.add(target)
            touched.setdefault(id(e), set()).add("icd10")
        elif part == "entry" and e:
            if _protected(c, e):
                raise ValueError(f"entry: {target!r} cannot be taken out: {why[0]}")
            i = diff.index(e); diff.pop(i); _renumber(qt, lambda n, i=i: None if n == i else n - (n > i))
        elif part == "order":                    # the refused working diagnosis changes places with the confirmed one
            free = [i for i, d in enumerate(diff) if i and not d["working"]]
            t = next((i for i in free if normalise_dx(diff[i]["name"]).lower() == normalise_dx(c["truth_norm"]).lower()), None)
            if c["scenario"] == "right":
                t = next((i for i, d in enumerate(diff) if d["working"]), None)
            if t is None:
                r = truth_rank(c["truth_norm"], [diff[i]["name"] for i in free]); t = free[r - 1] if r else None
            if t is None:
                raise ValueError("order: the confirmed diagnosis is not in the list")
            a, b = diff[0], diff[t]
            a["likelihood"], b["likelihood"] = b["likelihood"], a["likelihood"]; diff[0], diff[t] = b, a
            for x in (a, b):
                touched.setdefault(id(x), set()).add("likelihood")
            _renumber(qt, lambda n, t=t: {0: t, t: 0}.get(n, n))
        elif part not in ("anchoring", "flags", "list"):
            raise ValueError(f"{part}: {why[0]}")
        rec["repairs"].append({"part": part, "target": target, "why": why[:3]})
    if gone or any(p == "list" for p, _ in by):
        rec["banned_names"] = rec.get("banned_names", []) + [g for g in gone]
        extend(c, resp, text, article, llm, rec)
    why = [w for (p, _), ws in by.items() if p == "anchoring" for w in ws]
    if why:
        anchoring(c, resp, text, article, llm, rec, why)
    fl = {t: ws for (p, t), ws in by.items() if p == "flags"}
    if fl:
        old = rec.get("flag_detail") or []
        keep = [x for i, x in enumerate(old) if i not in fl and None not in fl]
        flags(c, resp, text, article, llm, rec, keep, [f"{old[t]['text'] + ': ' if t is not None and t < len(old) else ''}{w}" for t, ws in fl.items() for w in ws])


# ---------------------------------------------------------------- one case
def _final(c, job, resp, qt, r, case, text, article, orig, touched, rec):
    """All checks on the complete answer. Returns (problems, training pairs)."""
    probs = [x for x in _problems(c, resp, text, article, rec) if not (resp["redFlags"] == ["none"] and re.search("red ?flag", x, re.I))]
    diff, wd, pair = resp["differential"], c.get("wd"), {}
    if len(diff) < N_DX - 1:
        probs.append(f"{len(diff)} diagnoses instead of {N_DX}")
    if sum(d["working"] for d in diff) != bool(wd):
        probs.append("exactly one entry must be the working diagnosis" if wd else "no entry may be the working diagnosis")
    if c["scenario"] == "wrong" and diff[0]["working"]:
        probs.append("the wrong working diagnosis is the first entry")
    if c["scenario"] == "right" and not diff[0]["working"]:
        probs.append("the right working diagnosis is not the first entry")
    probs += [f"ICD-10 for {d['name']!r}: no official entry or category was found" for d in diff if (d["name"], d["icd10"]) not in rec["_code_ok"]]
    probs += [f"{diff[i]['name']!r} repeats another entry" for i in _repeats(c, diff)]
    dx = _compact(resp, DX_KEYS)
    pair["dx"] = {"id": c["id"], "kind": "dx", "prompt": M.p_dx(text), "response": dx}
    qt_txt = DUMMY_QT
    if job["kind"] == "original":                # the questions/tests answer stays; only the diagnosis list in its prompt grows
        out, _ = roundtrip(case, dx, DUMMY_QT)
        dx_list = "\n".join(f"{i}. {d['name']}" for i, d in enumerate(out["differential"]))
        qt_txt = r["qt"]["response"] if qt == json.loads(r["qt"]["response"]) else _compact(qt, list(qt))
        if any(not (q["effects"].get("yes") or q["effects"].get("no")) for q in qt["questions"]):
            qt_txt = DUMMY_QT                    # a question was only about the diagnosis taken out: keep the first answer, leave this pair out
        else:
            pair["qt"] = {"id": c["id"], "kind": "qt", "prompt": M.p_qt(text, dx_list), "response": qt_txt}
    probs += [f"validator: {x}" for x in roundtrip(case, dx, qt_txt)[1]]
    for a, b in orig:                            # promise: old entries stay word for word, except fields repaired on purpose
        if any(b is d for d in diff) and any(a[k] != b[k] for k in ("icd10", "likelihood", "facts", "against") if k not in touched.get(id(b), ())):
            probs.append(f"other: old entry {b['name']!r} changed")
    return list(dict.fromkeys(probs)), pair


def rewrite_case(job: dict, llm) -> dict:
    t0 = time.time()
    c, r = job["case"], job["old"]
    rec = {"id": job["key"], "kind": job["kind"], "scenario": c["scenario"], "truth": c["truth_norm"], "wd": c.get("wd"), "wd_dropped": job["wd_dropped"],
           "status": "drop", "calls": 0, "log": [], "repairs": [], "codes": [], "_code_ok": set(), "provenance": r.get("provenance"), "layout": "split" if use_split_layout(c["id"]) else "plain"}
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
        named = next((d for d in resp["differential"] if wd and _is(d["name"], wd)), None)
        stale = bool(named) and not named["working"]      # the old answer marked and argued for another diagnosis than the doctor's
        if stale:
            for d in resp["differential"]:
                d["working"] = d is named
        qt = json.loads(r["qt"]["response"]) if job["kind"] == "original" else None
        rec["repeats_removed"] = drop_repeats(c, resp, qt)
        orig, touched = [(copy.deepcopy(d), d) for d in resp["differential"]], {}
        recode(c, resp, text, llm, rec, touched)
        must = wd if wd and not any(d["working"] for d in resp["differential"]) else None
        extend(c, resp, text, article, llm, rec, must)
        if must:
            for d in resp["differential"]:
                d["working"] = _is(d["name"], must)
        anchoring(c, resp, text, article, llm, rec, [f"it argued about another diagnosis; the working diagnosis is {wd}"] if stale else ())
        flags(c, resp, text, article, llm, rec)
        for k in range(REPAIRS + 1):
            probs, pair = _final(c, job, resp, qt, r, case, text, article, orig, touched, rec)
            if not probs or k == REPAIRS:
                break
            rec["log"].append({"step": "final", "attempt": k, "problems": probs[:8]})
            repair(c, resp, qt, [(*classify(x), x) for x in probs], text, article, llm, rec, touched)
        if "qt" in pair:
            rec["qt"] = pair["qt"]
        rec["qt_left_out"] = job["kind"] == "original" and "qt" not in pair
        rec["old"], rec["new"] = old, resp
        if probs:
            rec["why"] = "final: " + "; ".join(probs[:4])
        else:
            rec["status"] = "ok"
            rec["dx"] = pair["dx"]
    except ValueError as e:
        rec["why"] = str(e)[:400]
    except Exception as e:  # noqa: BLE001 - one bad case must not stop the run
        rec["why"] = f"error: {e!r}"[:400]
    if rec["status"] != "ok":
        rec.pop("qt", None)
    rec.pop("_code_ok", None)
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


# ---------------------------------------------------------------- after the independent review
def revise(job: dict, rec: dict, issues: list, llm) -> dict:
    """The teacher repairs only what the reviewer refused; then all final checks run again. Changes rec in place."""
    return _again(job, rec, lambda *a: repair(*a[:3], issues, *a[3:]), llm, "reviewer")


def drop_flags(job: dict, rec: dict, numbers: list) -> dict:
    """Take out red flags that were refused twice (no new text is written)."""
    def go(c, resp, qt, text, article, llm, rec, touched):
        rec["flag_detail"] = [x for i, x in enumerate(rec["flag_detail"]) if i not in numbers]
        resp["redFlags"] = [x["text"].strip() for x in rec["flag_detail"]] or ["none"]
        rec["none_after_refusals"] = not rec["flag_detail"]
    return _again(job, rec, go, None, "flags taken out")


def _again(job, rec, change, llm, tag):
    c, t0 = job["case"], time.time()
    case = official_case(c); text = M.case_text(case); article = c.get("article", "")
    resp = copy.deepcopy(rec["new"]); has = "qt" in rec
    r = {"qt": {"response": rec["qt"]["response"]}} if has else None
    j = {"kind": "original" if has else "twin"}
    qt = json.loads(rec["qt"]["response"]) if has else None
    rec["_code_ok"] = {(d["name"], d["icd10"]) for d in resp["differential"]}
    orig, touched = [(copy.deepcopy(d), d) for d in resp["differential"]], {}
    try:
        change(c, resp, qt, text, article, llm, rec, touched)
        probs, pair = _final(c, j, resp, qt, r, case, text, article, orig, touched, rec)
        if probs:
            raise ValueError("; ".join(probs[:3]))
        rec["new"] = resp; rec.update(pair)
    except ValueError as e:
        rec.update(status="drop", why=f"{tag}: {e}"[:400]); rec.pop("qt", None); rec.pop("dx", None)
    except Exception as e:  # noqa: BLE001
        rec.update(status="drop", why=f"error: {e!r}"[:400]); rec.pop("qt", None); rec.pop("dx", None)
    rec.pop("_code_ok", None)
    rec["seconds"] = round(rec.get("seconds", 0) + time.time() - t0, 1)
    return rec
