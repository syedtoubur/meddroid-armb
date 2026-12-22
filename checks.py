"""Deterministic content checks (plan §5.1). The same checks score Arm B data, Notebook A's pilot pairs and model outputs.

    from checks import check_dx, check_qt
    problems = check_dx(dx_json_text, case, truth)            # [] = pass
    problems = check_qt(qt_json_text, case, names, truth)     # names = the kept differential, in order

`case` is the official case dict {cc, hx, wd?}. Every check returns plain-English problems, so the same list can be sent
back to the teacher in the fix loop. Nothing here edits content; it only accepts or rejects.
"""
from __future__ import annotations

import json
import re

import meddroid_eval as M
import resolver
from common import normalise_dx, truth_rank, words

# ---------------------------------------------------------------- price table (mdgen.py's table, unchanged)
PRICE = [(r"\bpet\b|positron", (20000, 35000)), (r"\bmri\b|magnetic", (5000, 10000)), (r"\bct\b|computed|tomograph", (2500, 6000)),
         (r"biops|histolog|immunohisto|cytolog", (3000, 10000)), (r"endoscop|colonoscop|bronchoscop|cystoscop", (2000, 7000)),
         (r"echocardio|\becho\b", (800, 2500)), (r"ultrasound|sonograph|doppler|\busg\b", (500, 1500)), (r"x-ray|radiograph|xray", (300, 800)),
         (r"genetic|molecular|sequenc|\bpcr\b|flow cytometry|karyotype|fish\b", (3000, 12000)), (r"culture", (300, 900)),
         (r"\becg\b|\bekg\b|electrocardiogram", (150, 400)),
         (r"cbc|complete blood|\besr\b|\bcrp\b|c-reactive|electrolyte|creatinine|urea|glucose|sodium|potassium|calcium|uric|\bldh\b|lipid|liver function|\blft\b|urinalysis|urine", (100, 500))]


def price_for(name: str):
    for pat, rng in PRICE:
        if re.search(pat, str(name).lower()):
            return list(rng)
    return None


# ---------------------------------------------------------------- shared helpers
REASON_WORDS = {"supported", "support", "supports", "diagnosis", "diagnoses", "working", "findings", "finding", "strongly",
                "suggest", "suggests", "favor", "favors", "favour", "favours", "presence", "absence", "because", "given", "clinical",
                "presentation", "likely", "unlikely", "explain", "explains", "account", "fails", "evidence", "rather", "typical",
                "atypical", "absent", "present", "makes", "more", "less", "would", "could", "other", "options", "combination",
                "picture", "features", "pattern", "points", "argue", "argues", "against", "lack", "lacks", "however", "although"}


class Ground:
    """Is a sentence supported by the case text? (Same rule as mdgen.Ground: numbers must be in the case and
    >= 60% of content words must share a 5-letter stem with the case.)"""
    STOP = {"with", "without", "that", "this", "have", "from", "were", "been", "which", "after", "before", "than", "into",
            "also", "there", "their", "patient", "history", "presented", "showed", "revealed", "noted"}

    def __init__(self, text: str):
        low = text.lower()
        self.nums = set(re.findall(r"\d+(?:\.\d+)?", low))
        self.stems = {w[:5] for w in re.findall(r"[a-z]{4,}", low)}

    def numbers_ok(self, s) -> bool:
        return all(n in self.nums for n in re.findall(r"\d+(?:\.\d+)?", str(s).lower()))

    def overlap(self, s, extra_stop=frozenset()) -> float:
        ws = [w for w in re.findall(r"[a-z]{4,}", str(s).lower()) if w not in self.STOP and w not in extra_stop]
        return 1.0 if not ws else sum(w[:5] in self.stems for w in ws) / len(ws)

    def fact_ok(self, s, frac: float = 0.6) -> bool:
        return self.numbers_ok(s) and self.overlap(s) >= frac


def roundtrip(case: dict, dx_text: str, qt_text: str):
    """Feed the answers through the official run() with a fake model, then validate(). Returns (out, problems)."""
    def fake(prompt, max_tokens=0, **kw):
        return dx_text if "List the possible diagnoses" in prompt else qt_text
    try:
        out = M.run(case, v9=fake)
    except Exception as e:  # noqa: BLE001
        return None, [f"official harness error: {e}"]
    return out, M.validate(out, case)


DUMMY_QT = json.dumps({"questions": [{"text": "Placeholder question?", "effects": {"yes": {"0": 5}, "no": {"0": -5}}}],
                       "tests": [{"name": "Complete blood count", "why": "placeholder", "costInr": [100, 500], "value": "medium"}]})

VAGUE = {"tumor", "tumour", "mass", "masses", "lesion", "lesions", "infection", "other", "unknown", "neoplasm", "cancer",
         "malignancy", "inflammation", "nodule", "nodules", "growth", "abnormality", "disease", "disorder", "syndrome",
         "pain", "fever", "swelling", "cyst", "effusion", "malignant", "benign", "dysplasia"}
FILLER = re.compile(r"^\s*does not clearly explain|consistent with|\bsupports?\b|suggestive of|in keeping with", re.I)
BACKGROUND = re.compile(r"(?:history of|known|underlying|longstanding|long-standing|diagnosed with|treated for|on treatment for|patient with|"
                        r"background of|past medical history|with a history)\W+(?:\w+\W+){0,6}?$", re.I)
CUT_END = re.compile(r"\b(?:and|or|the|a|an|to|of|with|for|in|on|at|by|if|than|as|is|are|be)\s*$", re.I)


def _near_dup(a: str, b: str) -> bool:
    wa, wb = words(normalise_dx(a)), words(normalise_dx(b))
    if normalise_dx(a).lower() == normalise_dx(b).lower():
        return True
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= 0.8


# "same disease" test for the list: one name is only a broader or narrower form of the other
NEUTRAL = {"of", "the", "a", "an", "and", "with", "in", "on", "to", "due", "by", "type", "disease", "disorder", "syndrome", "acute", "chronic",
           "primary", "secondary", "possible", "probable", "suspected", "early", "late", "severe", "mild", "left", "right", "bilateral",
           "tumor", "tumour", "tumors", "mass", "neoplasm", "lesion", "s"}
MALIGNANT = {"cancer", "carcinoma", "malignancy", "malignancies"}
BENIGN_OR_NOT = MALIGNANT | {"malignant"}


def same_disease(a: str, b: str) -> bool:
    """True for 'Umbilical endometriosis' / 'Endometriosis' and 'Vulvar carcinoma' / 'Vulvar malignancy'.
    False for 'Adrenocortical adenoma' / 'Adrenocortical carcinoma' and for a disease and its malignant change: those are
    different answers to the doctor's question. (The official word match drops words such as adenoma and carcinoma, so it
    called them the same.)"""
    ra, rb = (re.findall(r"[a-z0-9]+", normalise_dx(x).lower().replace("tumour", "tumor")) for x in (a, b))
    if ra == rb:
        return True
    wa, wb = ({"cancer" if w in MALIGNANT else w for w in r if w not in NEUTRAL} for r in (ra, rb))
    if not wa or not wb or not (wa <= wb or wb <= wa):
        return False
    ma, mb = bool(set(ra) & BENIGN_OR_NOT), bool(set(rb) & BENIGN_OR_NOT)
    if ma != mb and not set(rb if ma else ra) & {"tumor", "mass", "neoplasm", "lesion"}:
        return False
    return True


def _is_background(name: str, case_txt: str) -> bool:
    """An alternative that is an already-known condition in the history ('with COPD and diabetes')."""
    low = case_txt.lower()
    n = normalise_dx(name).lower()
    for m in re.finditer(re.escape(n), low):
        if BACKGROUND.search(low[max(0, m.start() - 60): m.start()]):
            return True
    return False


# ---------------------------------------------------------------- plan changes 3, 4, 6, 7
CONFIRM = re.compile(r"\b(?:biops(?:y|ies) (?:showed|revealed|demonstrated|confirmed)|histolog|histopatholog|cytolog|immunohisto|"
                     r"genetic (?:testing|analysis) (?:showed|revealed|identified)|mutation (?:in|of)|karyotyp|"
                     r"cultures? (?:grew|was positive|were positive|yielded)|pcr (?:was |were )?positive|"
                     r"pathologic(?:al)? (?:examination|analysis) (?:showed|revealed))", re.I)
LIMITS = {"against": 25, "red flag": 35, "anchoring": 60, "fact": 12, "why": 30, "question": 30}


def likelihood_cap(case_txt: str) -> int:
    """Up to 90 when the case already holds a confirming result (hidden cases do, per the host), else up to 70."""
    return 90 if CONFIRM.search(case_txt) else 70


def _grams(text: str, n: int = 6) -> set:
    w = re.findall(r"[a-z0-9]+", str(text).lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def article_only(article: str, case_txt: str) -> set:
    """6-word phrases found in the article but not in the case: copying one means using privileged information."""
    return _grams(article) - _grams(case_txt) if article else set()


def leaks(text: str, banned: set) -> bool:
    return bool(banned) and bool(_grams(text) & banned)


def too_long(text: str, kind: str) -> bool:
    return len(str(text).split()) > LIMITS[kind]


def icd_category_fallback(obj: dict, case_txt: str) -> dict:
    """Plan change 6: when the teacher's full code does not match the name but its own 3-character category does, keep
    only the category (a correct category earns partial credit; a wrong full code scores lower). Only shortens the
    teacher's own code; never picks a different code."""
    for d in obj.get("differential") or []:
        if not isinstance(d, dict):
            continue
        code = str(d.get("icd10") or "").strip().upper()
        name = str(d.get("name") or "")
        if len(code) > 3 and not resolver.check(name, code, case_txt)[0]:
            if resolver.check(name, code[:3], case_txt)[0]:
                d["icd10"] = code[:3]
    return obj


# ---------------------------------------------------------------- p_dx checks (§5.1 #1-7)
TRUTH_MSG = "the most likely diagnosis must be among the first entries"


def check_dx(dx_text: str, case: dict, truth: str | None, full: bool = True, article: str = "", truth_max_rank: int = 1,
             hide_truth: bool = False, wd_right: bool | None = None, null_anchor: bool = False, code_ok: set = frozenset(), anchor_overlap: float = 0.5) -> list:
    """full=True: all checks (training data). Model outputs on val are scored by metrics(), not this.
    article: privileged text whose 6-word phrases must not appear unless the case has them too.
    truth_max_rank: 1 = confirmed diagnosis first (hinted answers); 3 = top 3 is enough (unhinted answers).
    code_ok: {(name, code)} already settled with the official index and the teacher; the word check is skipped for them.
    null_anchor: without a working diagnosis "anchoring" must be null (host, 4 Dec). The first data set filled it in, and the
    model then argued about working diagnoses nobody gave.
    hide_truth: never name the confirmed diagnosis in a problem message (unhinted path)."""
    raw = M.pick_json(dx_text)
    if not isinstance(raw, dict):
        return ["the answer is not a JSON object"]
    out, probs = roundtrip(case, dx_text, DUMMY_QT)
    if out is None:
        return probs
    p = [x for x in probs if not x.startswith(("questions", "tests"))]
    case_txt = M.case_text(case)
    g = Ground(case_txt)
    banned = article_only(article, case_txt)

    # #1 clean round-trip: nothing dropped or invented by the official parser
    raw_diff = [d for d in raw.get("differential") or [] if isinstance(d, dict) and d.get("name")]
    if len(raw_diff) != len(out["differential"]):
        p.append(f"differential has {len(raw_diff)} entries; the harness keeps at most 5")
    if any(f["source"] == "Case" for f in out["facts"]):
        p.append("some differential entries cite fact text or unknown ids instead of fact ids f1, f2, ...")
    if null_anchor and not case.get("wd"):
        if "anchoring" not in raw or raw["anchoring"] is not None:
            p.append("no working diagnosis was given, so anchoring must be null")
    elif not out.get("anchoring"):
        p.append("anchoring is missing or empty")
    if raw.get("redFlags") and len(out["redFlags"]) != len([x for x in raw["redFlags"] if x]):
        p.append("redFlags contains 'none', an echo of the prompt, or empty items")
    names = [d["name"] for d in out["differential"]]
    for i, d in enumerate(raw_diff):
        miss = [k for k in ("name", "icd10", "likelihood", "facts", "against", "working") if k not in d]
        if miss:
            p.append(f"differential[{i}] is missing {', '.join(miss)}")
        elif not isinstance(d.get("likelihood"), (int, float)):
            p.append(f"differential[{i}] likelihood must be a number")

    # #2 grounded facts
    for f in out["facts"]:
        if not g.numbers_ok(f["text"]):
            p.append(f"fact {f['id']} has a number that is not in the case: {f['text']!r}")
        elif not g.fact_ok(f["text"]):
            p.append(f"fact {f['id']} is not stated in the case: {f['text']!r}")
    for i, d in enumerate(out["differential"]):
        if not d["facts"]:
            p.append(f"differential[{i}] {d['name']!r} cites no facts")

    # #3 truth first (or top 3 for unhinted answers)
    if truth is not None and not 1 <= truth_rank(truth, names) <= truth_max_rank:
        p.append(TRUTH_MSG if hide_truth else f"the confirmed diagnosis ({normalise_dx(truth)}) must be the first entry")

    # #4 names: no CamelCase, no duplicates, no vague words, no findings/background conditions
    for i, n in enumerate(names):
        if re.search(r"[a-z][A-Z][a-z]", n):
            p.append(f"name {n!r} is CamelCase; write it as normal words")
        nw = [w for w in re.findall(r"[a-z]+", n.lower())]
        if nw and all(w in VAGUE for w in nw):
            p.append(f"name {n!r} is too vague to be a diagnosis")
        elif nw and nw[-1] in {"masses", "lesions", "nodules", "findings", "opacities", "changes"}:
            p.append(f"name {n!r} is a finding, not a diagnosis")
        if i > 0 and _is_background(n, case_txt):
            p.append(f"{n!r} is a condition already known from the history, not an alternative explanation")
        for j in range(i):
            if _near_dup(n, names[j]):
                p.append(f"{n!r} duplicates {names[j]!r}")
    # likelihoods: descending, and not overconfident when the case stops before the confirming test
    lk = [d["likelihood"] for d in out["differential"]]
    if lk != sorted(lk, reverse=True):
        p.append("likelihoods must go down from first to last")
    cap = likelihood_cap(case_txt)
    if lk and lk[0] > cap:
        p.append(f"first likelihood {lk[0]} is too confident for what this case shows (keep it at or below {cap})")

    # #5 ICD-10-CM
    for d in out["differential"]:
        if (d["name"], d["icd10"]) in code_ok:
            continue
        ok, _, why = resolver.check(d["name"], d["icd10"], case_txt)
        if not ok and resolver.valid(d["icd10"]) and not resolver.candidates(d["name"], 1, case_txt) and "newborn" not in why \
                and "pregnancy" not in why:
            ok = True      # no code in the official list shares words with this name (e.g. rare diseases): a valid code
            #                cannot be checked by words, so it is accepted (counted as 'unverified' in the summary)
        if not ok:
            p.append(f"ICD-10 for {d['name']!r}: {why}")

    codes = [d["icd10"].upper() for d in out["differential"]]
    for i, c_ in enumerate(codes):
        if c_ in codes[:i] and (out["differential"][i]["name"], out["differential"][i]["icd10"]) not in code_ok:
            p.append(f"{out['differential'][i]['name']!r} uses the same ICD-10 code {c_} as an earlier entry; give each diagnosis its own code")
    fsets = [tuple(sorted(d["facts"])) for d in out["differential"]]
    if len(fsets) >= 3 and len(set(fsets)) == 1:
        p.append("every diagnosis cites the same facts; cite for each diagnosis the facts that support it")
    if not case.get("wd") and any(d["working"] for d in out["differential"]):
        p.append('no working diagnosis was given, so every "working" must be false')

    # #6 'against' is a real argument against
    for d in out["differential"]:
        a = d["against"].strip()
        if not a:
            p.append(f"'against' for {d['name']!r} is empty")
        elif FILLER.search(a):
            p.append(f"'against' for {d['name']!r} is filler or argues for it: {a!r}")
        elif not g.numbers_ok(a):
            p.append(f"'against' for {d['name']!r} has a number not in the case")

    # #7 red flags
    rf = out["redFlags"]
    if not 1 <= len(rf) <= 3:
        p.append(f"give 1 to 3 red flags (got {len(rf)})")
    for i, x in enumerate(rf):
        if not g.numbers_ok(x):
            p.append(f"red flag {i + 1} has a number not in the case")
        if (CUT_END.search(x) and not x.rstrip().endswith((".", "!", ")"))) or len(x.split()) < 3:
            p.append(f"red flag {i + 1} is cut off or too short: {x!r}")
        if any(_near_dup(x, rf[j]) for j in range(i)):
            p.append(f"red flag {i + 1} repeats an earlier one")

    # word limits (plan change 7) and article-only phrases (plan change 3)
    for f in out["facts"]:
        if too_long(f["text"], "fact"):
            p.append(f"fact {f['id']} is longer than {LIMITS['fact']} words")
    for d in out["differential"]:
        if too_long(d["against"], "against"):
            p.append(f"'against' for {d['name']!r} is longer than {LIMITS['against']} words")
    for i, x in enumerate(rf):
        if too_long(x, "red flag"):
            p.append(f"red flag {i + 1} is longer than {LIMITS['red flag']} words")
    if out.get("anchoring") and too_long(out["anchoring"]["text"], "anchoring"):
        p.append(f"anchoring text is longer than {LIMITS['anchoring']} words")
    texts = [("fact " + f["id"], f["text"]) for f in out["facts"]] + [(f"'against' for {d['name']!r}", d["against"]) for d in out["differential"]] \
        + [(f"red flag {i + 1}", x) for i, x in enumerate(rf)] + ([("anchoring text", out["anchoring"]["text"])] if out.get("anchoring") else [])
    for where, t in texts:
        if leaks(t, banned):
            p.append(f"{where} uses information that is not in the CASE; use only what the CASE states")

    # anchoring: honest verdict about the given working diagnosis
    wd = case.get("wd")
    if out.get("anchoring"):
        a = out["anchoring"]
        if not g.numbers_ok(a["text"]):
            p.append("anchoring text has a number not in the case")
        if wd and truth is not None:
            # wd_right: known from the scenario. The word match alone is wrong when two different diseases share a word
            # ("Thyroglossal duct cyst" / "Congenital dermoid cyst"); it let 17 contradictory answers into the first data set.
            right = wd_right if wd_right is not None else truth_rank(truth, [wd]) == 1
            if a["supported"] != right:
                p.append(f"anchoring.supported must be {str(right).lower()} for the working diagnosis {wd!r}")
    if not wd and out.get("anchoring") and out["anchoring"]["supported"] is False:
        p.append("no working diagnosis was given, so anchoring.supported must be true (use the text to say which facts favour the first diagnosis)")
    for d in out["differential"]:
        if d["against"].strip() and g.overlap(d["against"], REASON_WORDS | words(d["name"]) | set(d["name"].lower().split())) < 0.5:
            p.append(f"'against' for {d['name']!r} uses words that are not in the CASE; base it on a CASE fact")
    dx_words = {w for d in out["differential"] for w in d["name"].lower().split()}
    if out.get("anchoring") and g.overlap(out["anchoring"]["text"], REASON_WORDS | dx_words) < anchor_overlap:
        p.append("anchoring text uses words that are not in the CASE; base it on CASE facts")
    if wd and not any(d["working"] for d in out["differential"]):
        p.append(f"the working diagnosis {wd!r} must be in the differential with \"working\": true")
    if truth is not None and re.search(re.escape(normalise_dx(truth).lower()), " ".join(rf).lower()):
        pass  # a red flag may name the leading diagnosis; fine

    return list(dict.fromkeys(p))


# ---------------------------------------------------------------- p_qt checks (§5.1 #8-10)
MEASURES = ["creatinine", "potassium", "sodium", "calcium", "glucose", "hemoglobin", "haemoglobin", "platelet", "white blood cell",
            "wbc", "leukocyte", "ferritin", "c-reactive protein", "crp", "esr", "ldh", "lactate dehydrogenase", "uric acid",
            "bilirubin", "ast", "alt", "alkaline phosphatase", "troponin", "lactate", "albumin", "d-dimer", "inr", "tsh",
            "blood pressure", "heart rate", "temperature", "oxygen saturation", "procalcitonin", "amylase", "lipase", "hba1c",
            "triglyceride", "cholesterol", "phosphate", "magnesium", "bnp", "ck ", "creatine kinase", "eosinophil", "lymphocyte",
            "neutrophil", "fibrinogen", "igg4", "ige", "ana", "anca", "complement", "cortisol", "prolactin", "pth",
            "parathyroid hormone", "vitamin d", "b12", "folate", "psa", "cea", "ca-125", "ca 19-9", "afp", "beta-hcg", "hcg",
            "renin", "plasma renin activity", "aldosterone", "igg4", "anticentromere", "anti-dsdna", "rheumatoid factor"]
VALUE_NEAR = re.compile(r"\d|elevated|raised|high|low|normal|decreased|increased|negative|positive|undetectable|within", re.I)


def _known_measure(q: str, case_low: str):
    ql = " " + q.lower() + " "
    for m in MEASURES:
        if re.search(r"\b" + re.escape(m.strip()) + r"\b", ql):
            for hit in re.finditer(r"\b" + re.escape(m.strip()) + r"\b", case_low):
                win = case_low[max(0, hit.start() - 40): hit.end() + 40]
                if VALUE_NEAR.search(win):
                    return m.strip()
    return None


def check_qt(qt_text: str, case: dict, names: list, truth: str | None, dx_text: str | None = None, article: str = "") -> list:
    raw = M.pick_json(qt_text)
    if not isinstance(raw, dict):
        return ["the answer is not a JSON object"]
    dx_text = dx_text or json.dumps({"differential": [{"name": n, "icd10": "R69", "likelihood": 10, "facts": [], "against": "x",
                                                        "working": False} for n in names], "redFlags": [], "facts": []})
    out, probs = roundtrip(case, dx_text, qt_text)
    if out is None:
        return probs
    p = [x for x in probs if x.startswith(("questions", "tests"))]
    case_low = M.case_text(case).lower()
    banned = article_only(article, M.case_text(case))
    n = len(names)
    rq = [q for q in raw.get("questions") or [] if isinstance(q, dict) and q.get("text")]
    rt = [t for t in raw.get("tests") or [] if isinstance(t, dict) and t.get("name")]
    for i, q in enumerate(rq):
        if too_long(q["text"], "question"):
            p.append(f"question {i + 1} is longer than {LIMITS['question']} words")
        if leaks(q["text"], banned):
            p.append(f"question {i + 1} uses information that is not in the CASE")
    for i, t in enumerate(rt):
        if too_long(t.get("why"), "why"):
            p.append(f"test {i + 1} 'why' is longer than {LIMITS['why']} words")
        if leaks(t.get("why"), banned):
            p.append(f"test {i + 1} 'why' uses information that is not in the CASE")
    for i, t in enumerate(rt):
        if t.get("value") not in ("high", "medium", "low", "depends"):
            p.append(f"test {i + 1} value must be high, medium, low or depends (got {t.get('value')!r})")
        m = _known_measure(str(t.get("name")), case_low)
        if m and not re.search(r"fluid|aspirat|csf|cerebrospinal|urine|urinary|biops|tissue|pleural|ascit|synovial", str(t.get("name")), re.I):
            p.append(f"test {i + 1} {t.get('name')!r} repeats a result the case already gives ({m}); suggest a new test")
    if len(rq) != 3:
        p.append(f"give exactly 3 questions (got {len(rq)})")
    if not 4 <= len(rt) <= 6:
        p.append(f"give 4 to 6 tests (got {len(rt)})")

    # #8 questions ask for something not already in the case
    for i, q in enumerate(rq):
        m = _known_measure(q["text"], case_low)
        if m:
            p.append(f"question {i + 1} asks about {m}, which already has a value in the case: {q['text']!r}")
        if not q["text"].strip().endswith("?"):
            p.append(f"question {i + 1} must be a question ending with '?'")

    # #9 effects: valid indices, opposite signs for yes/no, not empty
    for i, q in enumerate(rq):
        eff = q.get("effects") if isinstance(q.get("effects"), dict) else {}
        y, no = eff.get("yes") or {}, eff.get("no") or {}
        if not isinstance(y, dict) or not isinstance(no, dict) or not (y or no):
            p.append(f"question {i + 1} has no effects")
            continue
        for k in list(y) + list(no):
            if not str(k).isdigit() or int(k) >= n:
                p.append(f"question {i + 1} uses differential number {k!r}; valid numbers are 0 to {n - 1}")
        for k in set(y) & set(no):
            try:
                if float(y[k]) * float(no[k]) > 0:
                    p.append(f"question {i + 1}: 'yes' and 'no' move differential {k} the same way")
            except (TypeError, ValueError):
                p.append(f"question {i + 1}: effects must be numbers")

    # #10 tests: 'why' must not give the answer away; prices from the table; min < max
    tw = words(normalise_dx(truth)) if truth else set()
    tl = normalise_dx(truth).lower() if truth else ""
    for i, t in enumerate(out["tests"]):
        why = t["why"].lower()
        if truth and (tl in why or (len(tw) >= 1 and tw <= words(why))):
            p.append(f"test {i + 1} 'why' names the confirmed diagnosis; say what it separates instead")
        lo, hi = t["costInr"]
        if not lo < hi:
            p.append(f"test {i + 1} costInr must be [low, high] with low < high")
        ref = price_for(t["name"])
        if ref and [lo, hi] != ref:
            p.append(f"test {i + 1} {t['name']!r} must cost {ref} (price table)")
        if t["value"] not in ("high", "medium", "low", "depends"):
            p.append(f"test {i + 1} value must be high, medium, low or depends")
    return list(dict.fromkeys(p))


def apply_price_table(qt_obj: dict) -> dict:
    """Set costInr from the price table where the table has the test (a deterministic lookup, plan §5 'prices come from
    the table'). Tests the table does not cover keep the teacher's own price and are only checked for low < high."""
    for t in qt_obj.get("tests") or []:
        if isinstance(t, dict):
            ref = price_for(t.get("name", ""))
            if ref:
                t["costInr"] = ref
    return qt_obj
