"""One round of the generate -> check -> train -> exam loop (Syed's plan, 23 Dec).

armD chooses the disease NAMES from the case text alone. Everything else in a training answer (facts, "against", codes, red flags) is written and
checked by the teacher and the existing harness (rewrite.py, reviewer.py). The answer key is used only afterwards:
  - the right disease is among armD's names  -> it goes to the top in armD's own wording;
  - it is missing (or only named too broadly) -> the confirmed name goes to the top, armD's four other names stay;
  - the case text does not support it at all  -> the patient is left out (nothing to learn from a guess).
From round 2 on, half of the patients carry a doctor's working diagnosis, right or wrong (assign). armE left the verdict out in 45 of 200 answers after round 1,
whose new answers had none. The small model then writes its names from the prompt WITH the working diagnosis, as in real use.
Why: names written by the big teacher were nearly unpredictable for the small model, which made its lists collapse into repeats.
"""
from __future__ import annotations

import collections
import copy
import json
import random
import re

import meddroid_eval as M
import rewrite
from armb import DX_KEYS, _compact, official_case
from checks import VAGUE, Ground, _is_background, same_disease
from common import keep_row, looks_like_diagnosis, make_case, normalise_dx, truth_rank, use_split_layout
from judge import PROMPT as SAME_PROMPT
from select_cases import article_excerpt
from common import alternatives

HIT = ("SAME", "SPECIFIC")


# ---------------------------------------------------------------- 1 which patients
def key(s) -> str:
    """One key per disease: word order, plural 's and British spelling do not matter."""
    t = clean_name(s).lower().replace("tumour", "tumor").replace("haem", "hem").replace("oedema", "edema").replace("'s", "").replace("’s", "")
    return " ".join(sorted(re.findall(r"[a-z0-9]+", t)))


def clean_name(s) -> str:
    """The answer key writes some names as one word ('DiffuseLargeBCellLymphoma'); give them back their spaces. Hyphens become ordinary ones."""
    t = re.sub(r"[\u2010\u2011\u2012\u2013\u2014]", "-", re.sub(r"\s+", " ", str(s))).strip().strip(".")
    if " " not in t and re.search(r"[a-z][A-Z]", t):
        t = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", t).replace("Ig G", "IgG").replace("Ig A", "IgA").replace("Ig M", "IgM")
        t = " ".join(w.lower() if i and re.fullmatch(r"[A-Z][a-z]+", w) else w for i, w in enumerate(t.split()))
        return t
    return normalise_dx(t)


def _shingles(t, n=8):
    w = re.findall(r"[a-z0-9]+", t.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def pick(rows, exclude, n_dis=50, n_learn=3, n_exam=2, seed=42, skip=frozenset()):
    """rows: train.parquet records. Returns (learn, exam, stats): different patients of the same diseases, never the same or a copied text.
    skip: keys of diseases that an earlier round already used."""
    st, groups = collections.Counter(), collections.defaultdict(list)
    for r in rows:
        i, truth = str(r["pmcid"]), clean_name(r["final_diagnosis"])
        if i in exclude: st["used before, or val/test"] += 1; continue
        if not keep_row(str(r["case_prompt"]), str(r["final_diagnosis"])): st["length"] += 1; continue
        if not looks_like_diagnosis(truth) or truth.lower() in VAGUE: st["not one clear disease name"] += 1; continue
        if truth.lower() in re.sub(r"\s+", " ", str(r["case_prompt"])).lower(): st["case states the answer"] += 1; continue
        groups[key(truth)].append(r)
    rng, out, need = random.Random(seed), {"learn": [], "exam": []}, n_learn + n_exam
    keys = sorted(k for k, v in groups.items() if len(v) >= need and k not in skip); st["diseases with enough patients"] = len(keys); rng.shuffle(keys)
    done = 0
    for k in keys:
        g, seen, rs = groups[k][:], [], []
        rng.shuffle(g)
        for r in g:
            s = _shingles(str(r["case_prompt"]))
            if any(len(s & x) > 0.05 * min(len(s), len(x)) for x in seen): st["text shared with another patient"] += 1; continue
            seen.append(s); rs.append(r)
            if len(rs) == need: break
        if len(rs) < need: continue
        spell = collections.Counter(clean_name(r["final_diagnosis"]) for r in groups[k]); one_word = {clean_name(r["final_diagnosis"]) for r in groups[k] if " " not in str(r["final_diagnosis"]).strip()}
        name = max(spell, key=lambda n: (n not in one_word, spell[n], n))      # one spelling for one disease: the most common one that was written normally
        for part, sub in (("learn", rs[:n_learn]), ("exam", rs[n_learn:])):
            for r in sub:
                truth = name
                out[part].append({"id": str(r["pmcid"]), **make_case(r["case_prompt"]), "truth": str(r["final_diagnosis"]).strip(), "truth_norm": truth, "disease": k,
                                  "alternatives": alternatives(r.get("diagnostic_reasoning"), truth), "article": article_excerpt(r.get("text")), "scenario": "none", "wd": None})
        done += 1
        if done == n_dis: break
    st["diseases taken"] = done
    return out["learn"], out["exam"], st


def wrong_wd(c, refused=()):
    """A believable wrong working diagnosis: a disease the treating doctors themselves considered and excluded, first the one they suspected at the start."""
    for a in sorted(c["alternatives"], key=lambda a: not a["initial"]):
        n = normalise_dx(a["name"])
        if (n not in refused and "*" not in refused and looks_like_diagnosis(n) and _usable(n) and len(n.split()) <= 5 and not re.search(r"[()\[\]/;]", n) and not same_disease(n, c["truth_norm"]) and not truth_rank(c["truth_norm"], [n])
                and not re.search(r"\b(?:tumou?rs|cancers|masses|lesions|diseases|disorders|infections|conditions|causes|process|artifacts?|artefacts?|vaccination|therapy|treatment|etiolog\w*|patholog\w*|malignanc\w*)$", n, re.I)
                and not _is_background(n, c["hx"])):
            return n
    return None


def assign(learn, n_right, n_wrong, seed=42, refused=None) -> collections.Counter:
    """Give n_right patients the right and n_wrong a wrong working diagnosis (at most one of each per disease, so no disease always gets the same verdict); the rest have none."""
    rng, order = random.Random(seed), learn[:]
    rng.shuffle(order)
    for sc, n in (("wrong", n_wrong), ("right", n_right)):
        used = set()
        for c in order:
            if n and c["scenario"] == "none" and c["disease"] not in used:
                wd = wrong_wd(c, (refused or {}).get(c["id"], ())) if sc == "wrong" else c["truth_norm"]
                if wd: c.update(scenario=sc, wd=wd); used.add(c["disease"]); n -= 1
    return collections.Counter(c["scenario"] for c in learn)


def bare(c) -> dict:
    """The same patient without the doctor's opinion."""
    return {**c, "wd": None, "scenario": "none"}


# ---------------------------------------------------------------- 2 armD's names
def prompt_of(c) -> str:
    return M.p_dx(M.case_text(official_case(c)))


def names_of(raw) -> list:
    """Diagnosis names of one (possibly cut) answer, at most 5."""
    out = []
    for x in re.findall(r'"name"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)[:5]:
        try: x = json.loads(f'"{x}"')
        except ValueError: pass
        x = re.sub(r"\s+", " ", x).strip()
        if x: out.append(x)
    return out


def _usable(n) -> bool:
    return 3 <= len(n) <= 90 and n.lower() not in VAGUE and not re.match(r"other\b|unknown|condition$|none$", n, re.I)


def settle_names(c, tries, label) -> dict:
    """tries: the name lists armD wrote for one patient. label(truth, name) -> SAME | SPECIFIC | CATEGORY | NO.
    Returns the five names for training and how they came about. A right working diagnosis stands first. A wrong one stays in the list where the small model
    put it, but never first (last, when the model left it out)."""
    wd, sc = c.get("wd"), c["scenario"]
    if sc == "wrong" and label(c["truth_norm"], wd) != "NO":
        return {"names": [], "how": "the working diagnosis is not wrong"}
    tries = [[n for n in t if _usable(n)] for t in tries]; tries = [t for t in tries if t]
    if not tries:
        return {"names": [], "how": "no list"}
    lab = {n: label(c["truth_norm"], n) for n in dict.fromkeys(x for t in tries for x in t)}
    differ = lambda t: sum(not any(same_disease(x, y) for y in t[:i]) for i, x in enumerate(t))  # noqa: E731
    hits = sorted((t.index(n), -differ(t), k, n) for k, t in enumerate(tries) for n in t if lab[n] in HIT)
    own_clean = any(any(lab[n] in HIT for n in t) and len(t) == 5 and differ(t) == 5 for t in tries)
    base = hits[0][2] if hits else max(range(len(tries)), key=lambda k: differ(tries[k]))
    top = wd if sc == "right" else hits[0][3] if hits else c["truth_norm"]
    freq = collections.Counter(n.lower() for t in tries for n in set(t)); first = {}
    for k, t in enumerate([tries[base]] + tries):
        for i, n in enumerate(t): first.setdefault(n, (k > 0, -freq[n.lower()] if k else 0, i))
    names = [top]
    for n in sorted(first, key=first.get):                      # first the base list in its own order, then the names armD wrote most often
        if len(names) == 5: break
        if lab[n] == "NO" and not any(same_disease(n, x) for x in names): names.append(n)
    if sc == "wrong":
        if same_disease(wd, top): return {"names": [], "how": "the working diagnosis is not wrong"}
        at = next((i for i, n in enumerate(names) if same_disease(n, wd)), min(len(names), 4)); names[at:at + 1] = [wd]
        names = [n for i, n in enumerate(names) if i <= at or not same_disease(n, wd)]
    return {"names": names, "how": "own" if hits else "added", "own_clean": own_clean, "tries_with_right": sum(any(lab[n] in HIT for n in t) for t in tries), "tries": len(tries),
            "tries_five_different": sum(len(t) == 5 and differ(t) == 5 for t in tries), "broader_only": not hits and "CATEGORY" in lab.values()}


def ask_label(llm, truth, name) -> str:
    raw = llm([{"role": "user", "content": SAME_PROMPT.format(truth=truth, name=name)}], 8, 0.0).upper()
    m = re.search(r"SAME|SPECIFIC|CATEGORY|\bNO\b", raw)
    return m.group(0) if m else "NO"


def ask_support(llm, c, name) -> bool:
    raw = llm([{"role": "user", "content": f"CASE\n{M.case_text(official_case(bare(c)))}\n\nA careful specialist has only this CASE. Do its facts give a real reason to put \"{name}\" among the five most likely diagnoses? "
                f"Say NO if nothing in the CASE points to it or the organ does not fit. Answer YES or NO."}], 8, 0.0)
    return raw.strip().upper().startswith("YES")


# ---------------------------------------------------------------- 3 the teacher writes the evidence for these names
def fill(c, names, llm, rec) -> dict:
    case = official_case(c); text = M.case_text(case); wd = c.get("wd"); own = M.case_text(official_case(bare(c))); plain = Ground(own)
    told = lambda t: re.search(r"working diagnosis", t, re.I) or not plain.fact_ok(t) or (wd.lower() in t.lower() and wd.lower() not in own.lower())  # noqa: E731
    c = {**c, "truth_norm": names[0]}
    opinion = '\n7. "Doctor\'s working diagnosis" in the CASE is only an opinion. Never list it as a fact and never use it as an argument.' if wd else ""
    prompt = f"""A list of possible diagnoses for the CASE below is fixed. Write the evidence for it.
DIAGNOSES (keep these names, exactly as written, in this order)
{chr(10).join(f"{i + 1}. {n}" for i, n in enumerate(names))}

RULES
1. "facts": 4 to 12 short facts copied from the CASE (each at most 12 words), with ids f1, f2, ... and "source" History, Examination or Lab results.
2. For each diagnosis "facts" holds the ids that speak for THIS diagnosis. Different diagnoses rest on different facts; never give all of them the same ids.
3. "against": at most 25 words, in your own words; one real fact from the CASE that argues against this diagnosis, or the key finding it fails to explain. A different sentence for each diagnosis. Use the words and numbers of the CASE. Never "consistent with", "supports" or "does not clearly explain".
4. "likelihood": honest numbers going down from first to last; at most 70 for the first.
5. "icd10": your best ICD-10-CM code, different for each diagnosis.
6. Use only what the CASE states. Never say that a diagnosis is confirmed.{opinion}

CASE
{text}

Reply with JSON only: {{"facts":[{{"id":"f1","text":"short fact","source":"History"}}],"differential":[{{"name":"name","icd10":"code","likelihood":60,"facts":["f1"],"against":"one sentence"}}]}}"""

    def build(o):
        F = [{"id": str(f["id"]), "text": str(f["text"]).strip(), "source": str(f.get("source") or "History")} for f in o["facts"]]
        L = sorted((min(int(d["likelihood"]), 70) for d in o["differential"]), reverse=True)      # the order of the names is fixed, so the numbers follow it
        return {"differential": [{"name": n, "icd10": str(d["icd10"]).strip().upper(), "likelihood": lk, "facts": [str(x) for x in d["facts"]], "against": str(d["against"]).strip(), "working": bool(wd) and n == wd}
                                 for n, d, lk in zip(names, o["differential"], L)], "redFlags": ["none"], "anchoring": None, "facts": F}

    def soft(r):
        """Problems of single sentences: {name: [reasons]}. They are repaired one by one, the rest of the answer stays."""
        out, seen = {}, {}
        for d in r["differential"]:
            k = re.sub(r"\W+", " ", d["against"].lower()).strip()
            if k in seen: out.setdefault(d["name"], []).append(f"the same sentence is already used for {seen[k]!r}; use another fact")
            seen.setdefault(k, d["name"])
        for x in rewrite._problems(c, r, text, c.get("article", ""), rec):
            part, name = rewrite.classify(x)
            if part == "against" and name in names: out.setdefault(name, []).append(x)
        return out

    def check(o):
        try:
            if len(o["differential"]) != len(names): return [f"give exactly {len(names)} entries, one for each name"]
            if [key(d["name"]) for d in o["differential"]] != [key(n) for n in names]: return ["the names must stay exactly as given and in the same order"]
            r = build(o)
        except (KeyError, TypeError, ValueError) as e:
            return [f"a field is missing or has the wrong type: {e!r}"]
        p, ids = [], {f["id"] for f in r["facts"]}
        if not 4 <= len(ids) <= 12: p.append("give 4 to 12 facts")
        if wd: p += [f"{f['id']} is not a fact of the CASE but the doctor's opinion: {f['text']!r}" for f in r["facts"] if told(f["text"])]
        for d in r["differential"]:
            if not d["facts"] or set(d["facts"]) - ids: p.append(f"{d['name']}: cite at least one existing fact id")
        if len({tuple(sorted(d["facts"])) for d in r["differential"]}) < 3: p.append("the diagnoses rest on the same facts; cite for each one the facts that speak for it")
        # single 'against' sentences are repaired below; codes, red flags and repeated names have their own steps later
        return p + [x for x in rewrite._problems(c, r, text, c.get("article", ""), rec) if rewrite.classify(x)[0] not in ("against", "anchoring") and not re.search(r"ICD-10|red ?flag|duplicates |repeats another", x, re.I)]
    rec.setdefault("calls", 0); rec.setdefault("log", []); rec.setdefault("_code_ok", set())
    r = build(rewrite._step(llm, prompt, check, 1600, rec, "fill"))
    for _ in range(2):
        bad = soft(r)
        if not bad: break
        for d in r["differential"]:
            if d["name"] in bad: rewrite._fix_against(c, r, d, bad[d["name"]], text, c.get("article", ""), llm, rec)
    if soft(r):
        raise ValueError("fill: " + "; ".join(x for v in soft(r).values() for x in v)[:300])
    return r


def make_answer(c, s, llm):
    """The complete training answer for one patient: names s["names"] -> evidence -> codes, red flags and all final checks. Returns (job, record)."""
    pre, job = {}, {"key": c["id"], "kind": "twin", "case": {**copy.deepcopy(c), "truth_norm": s["names"][0]}, "old": {}, "old_wd": None, "wd_dropped": False}
    try:
        job["old"] = {"dx": {"response": _compact(fill(c, s["names"], llm, pre), DX_KEYS)}, "provenance": "armD-names"}
        r = rewrite.rewrite_case(job, llm)
    except ValueError as e:
        r = {"id": c["id"], "kind": "twin", "scenario": c["scenario"], "truth": c["truth_norm"], "wd": c.get("wd"), "status": "drop", "why": str(e)[:300], "calls": 0, "log": [], "repairs": [], "codes": [], "layout": "?", "seconds": 0}
    except Exception as e:  # noqa: BLE001 - one bad case must not stop the run
        r = {"id": c["id"], "kind": "twin", "scenario": c["scenario"], "truth": c["truth_norm"], "wd": c.get("wd"), "status": "drop", "why": f"error: {e!r}"[:300], "calls": 0, "log": [], "repairs": [], "codes": [], "layout": "?", "seconds": 0}
    r["calls"] += pre.get("calls", 0); r["log"] = pre.get("log", []) + r["log"]; r["names"] = s
    return job, r


def left_names(r) -> int:
    """How many names of a finished answer are not armD's (or the confirmed one): the teacher had to replace a refused entry."""
    have = {n.lower() for n in r["names"]["names"]}
    return sum(d["name"].lower() not in have for d in json.loads(r["dx"]["response"])["differential"])


# ---------------------------------------------------------------- 4 old pairs that keep the other skills alive
def replay(pairs, n_wd=75, n_qt=75, seed=42) -> list:
    """Working-diagnosis answers (half right, half wrong) and question/test answers of the first data set. Plain diagnosis answers are not replayed:
    their names are the big teacher's."""
    rng, dx = random.Random(seed), collections.defaultdict(list)
    for p in pairs:
        if p["kind"] == "dx":
            a = json.loads(p["response"])["anchoring"]
            if a: dx[a["supported"]].append(p)
    qt = [p for p in pairs if p["kind"] == "qt"]
    out = rng.sample(dx[True], min(n_wd // 2, len(dx[True]))) + rng.sample(dx[False], min(n_wd - n_wd // 2, len(dx[False]))) + rng.sample(qt, min(n_qt, len(qt)))
    return out
