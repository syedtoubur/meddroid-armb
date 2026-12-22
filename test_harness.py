"""Free CPU test of the rewrite (set ICD_FILE to icd10cm_2027.json): real kept answers, FAKE teacher (it picks the clinicians' alternatives and copies case
sentences). It tests the code, not medical quality.   python test_harness.py records.json   (records.json: {recs, chunk})"""
import collections, copy, json, random, re, sys, zlib

import checks, metrics, report, resolver, rewrite
import meddroid_eval as M

ALL = []                                # every diagnosis name in the kept answers: the fake teacher's vocabulary


def fake(seed):
    rng = random.Random(seed)

    def llm(msgs, max_tokens, temp):
        t = msgs[0]["content"]
        if "PICK ONE" in t: return "NONE" if zlib.crc32(t.encode()) % 12 == 0 else re.search(r"\n([A-Z][0-9][0-9A-Z][0-9A-Z.]*): ", t).group(1)
        if "Reply with the 3 characters only" in t: return "Q87" if zlib.crc32(t.encode()) % 2 else "not sure"
        if "Answer YES or NO" in t: return "YES"
        if "Answer (GOOD" in t: return "GOOD"
        if "Answer (VALID" in t: return "VALID"
        case = t.split("\nCASE\n", 1)[1].split("\n\nReply with JSON", 1)[0]
        sents = [s for s in re.split(r"(?<=[.!?])\s+", case) if 6 <= len(s.split()) <= 22] or [" ".join(case.split()[:14])]
        s = rng.choice(sents)
        if '"add"' in t:
            must = re.search(r'The first new entry must be "(.+?)"', t); k = int(re.search(r"Add exactly (\d)", t).group(1))
            have = re.search(r"list of possible diagnoses for the CASE below:\n(.*?)\n\n", t, re.S).group(1)
            names = ([must.group(1)] if must else []) + rng.sample(ALL, 9)
            if rng.random() < .3: names.insert(1 if must else 0, re.sub(r"^\d+\. | \(\d+%\)$", "", have.split("\n")[0]))      # sometimes repeats an entry on purpose
            add = []
            for n in names[:k]:
                c = resolver.candidates(n, 1)
                add.append({"name": n, "icd10": c[0][0] if c else "R69", "likelihood": 3, "facts": ["f1"], "against": " ".join(s.split()[:16]), "working": False})
            return json.dumps({"add": add})
        if '{"against":' in t: return json.dumps({"against": " ".join(s.split()[:16])})
        if '"redFlags"' in t:
            return json.dumps({"redFlags": [{"kind": "urgent", "case_fact": " ".join(s.split()[:9]), "danger": "x", "text": " ".join(s.split()[:22])}] if rng.random() < .8 else []})
        return json.dumps({"case_fact": " ".join(s.split()[:10]), "text": " ".join(s.split()[:20])})
    return llm


def names_test():
    same = [("Umbilical endometriosis", "Endometriosis"), ("Vulvar carcinoma", "Vulval malignancy".replace("Vulval", "Vulvar")), ("Lacrimal sac tumor", "Malignant melanoma of the lacrimal sac"),
            ("Femoral hernia", "Incarcerated femoral hernia"), ("Lymphadenitis", "Lymphadenitis"), ("Contrast induced sialadenitis", "Acute sialadenitis")]
    diff = [("Adrenocortical adenoma", "Adrenocortical carcinoma"), ("Follicular thyroid carcinoma", "Follicular thyroid adenoma"), ("Vulvar tuberculosis", "Vulvar cancer"),
            ("Osteochondroma", "Malignant transformation of the osteochondroma"), ("Borderline phyllodes tumor", "Malignant phyllodes tumor"), ("Bacterial meningitis", "Viral meningitis")]
    return [f"should be the same: {p}" for p in same if not checks.same_disease(*p)] + [f"should differ: {p}" for p in diff if checks.same_disease(*p)]


def repair_test(j, chunk):
    """Break one known part of good answers on purpose. The harness must repair that part and leave every other part alone."""
    bad, n = [], collections.Counter()
    cl = json.load(open("wd_cleanup.json")); jobs = [x for x in rewrite.plan(j["recs"], chunk, cl) if x["kind"] == "original" and x["key"] not in cl["rename"]]
    good = [(i, x) for i, x in enumerate(jobs) if (lambda r: r["status"] == "ok" and not r["repairs"] and not r["repeats_removed"])(rewrite.rewrite_case(x, fake(i)))]
    for what in ("against", "code", "entry", "order", "crash"):
        for i, x in [g for g in good if what != "order" or g[1]["case"]["scenario"] == "wrong"][:40]:
            y = copy.deepcopy(x); d = json.loads(y["old"]["dx"]["response"]); L = d["differential"]
            k = next((q for q in range(len(L) - 1, 0, -1) if not L[q]["working"]), None)
            if k is None: continue
            if what == "against": L[k]["against"] = "Consistent with everything seen on Mars yesterday"
            if what == "code":
                L[k]["icd10"] = "S90"
            if what == "entry": L[k]["name"] = "Mass"
            if what == "order":
                w = next(q for q in range(len(L)) if L[q]["working"])
                if w == 0: continue
                L[0]["likelihood"], L[w]["likelihood"] = L[w]["likelihood"], L[0]["likelihood"]; L[0], L[w] = L[w], L[0]
            y["old"]["dx"]["response"] = json.dumps(d, ensure_ascii=False)
            r = rewrite.rewrite_case(y, fake(i) if what != "crash" else lambda *a: 1 / 0); n[what, r["status"]] += 1
            if what == "crash":
                if r["status"] == "ok" or not r["why"].startswith("error"): bad.append(f"crash case {x['key']} was kept")
                continue
            if r["status"] != "ok":
                n[what, r["why"][:60]] += 1; continue
            if any(h == "unsettled" for *_x, h in r["codes"]): continue           # the entry was replaced: another path, checked in main
            new = json.loads(r["dx"]["response"])["differential"]; parts = {p["part"] for p in r["repairs"]}
            if parts != ({what} if what != "code" else set()): bad.append(f"{x['key']}: broke {what}, repaired {parts}")
            byname = {e["name"]: e for e in new}
            base = {e["name"]: e for e in json.loads(rewrite.rewrite_case(x, fake(i))["dx"]["response"])["differential"]}
            for q, e in enumerate(L):
                may = {"against": {"against"}, "code": {"icd10"}, "order": {"likelihood"}}.get(what, set()) if (q == k or what == "order") else set()
                if what == "entry" and q == k:
                    if e["name"] in byname: bad.append(f"{x['key']}: refused entry still there")
                    continue
                m = byname.get(e["name"])
                if not m or any(m[f] != (base[e["name"]] if f == "icd10" and e["name"] in base else e)[f] for f in ("icd10", "likelihood", "facts", "against") if f not in may): bad.append(f"{x['key']}: {what} repair touched {e['name']}")
            if what == "order" and new[0]["working"]: bad.append(f"{x['key']}: wrong working diagnosis still first")
            if what == "order" and "qt" in r:            # every effect must still belong to the same diagnosis name
                q0 = json.loads(y["old"]["qt"]["response"])["questions"]; q1 = json.loads(r["qt"]["response"])["questions"]
                nm = lambda Q, D: [{(k2, D[int(a)]["name"]): v for k2, m2 in z["effects"].items() for a, v in m2.items()} for z in Q]
                if nm(q0, L) != nm(q1, new): bad.append(f"{x['key']}: question effects moved to another diagnosis")
    print("repair test (part broken on purpose, result):", dict(n)); return bad


def main(path):
    j = json.load(open(path)); chunk = {c["id"]: c for c in j["chunk"]}; bad = names_test()
    ALL.extend(sorted({d["name"] for r in j["recs"] for d in json.loads(r["dx"]["response"])["differential"]}))
    jobs = rewrite.plan(j["recs"], chunk, json.load(open("wd_cleanup.json"))); before = copy.deepcopy(jobs)
    out = [rewrite.rewrite_case(x, fake(i)) for i, x in enumerate(jobs)]
    ok = [r for r in out if r["status"] == "ok"]
    if json.dumps(jobs, default=str) != json.dumps(before, default=str): bad.append("a job was changed by the rewrite")
    gone = collections.Counter()
    for r in ok:
        d = json.loads(r["dx"]["response"]); L = [x["name"] for x in d["differential"]]
        if (d["anchoring"] is None) != (r["scenario"] == "none"): bad.append(f"{r['id']}: anchoring null rule")
        if '"anchoring":null' not in r["dx"]["response"] and r["scenario"] == "none": bad.append(f"{r['id']}: key missing")
        if len({x.lower() for x in L}) < len(L): bad.append(f"{r['id']}: repeated name")
        if r["scenario"] != "none" and sum(x["working"] for x in d["differential"]) != 1: bad.append(f"{r['id']}: working flag")
        case = next(x["case"] for x in jobs if x["key"] == r["id"]); o, vp = checks.roundtrip(rewrite.official_case(case), r["dx"]["response"], r["qt"]["response"] if "qt" in r else checks.DUMMY_QT)
        if vp: bad.append(f"{r['id']}: official validator {vp[:2]}")
        if (o["anchoring"] is None) != (r["scenario"] == "none"): bad.append(f"{r['id']}: harness output anchoring")
        if "qt" in r:
            q = json.loads(r["qt"]["response"]); oldq = json.loads(next(x["old"]["qt"]["response"] for x in jobs if x["key"] == r["id"]))
            if not r["repeats_removed"] and not {p["part"] for p in r["repairs"]} & {"order", "entry", "code"} and r["qt"]["response"] != next(x["old"]["qt"]["response"] for x in jobs if x["key"] == r["id"]): bad.append(f"{r['id']}: questions changed")
            if [x["text"] for x in q["questions"]] != [x["text"] for x in oldq["questions"]] or q["tests"] != oldq["tests"]: bad.append(f"{r['id']}: question text changed")
            if any(int(n) >= len(L) for x in q["questions"] for m in x["effects"].values() for n in m): bad.append(f"{r['id']}: effect points outside the list")
    book = rewrite.icdlook.book(); per = collections.defaultdict(set)
    for r in ok:
        for d in json.loads(r["dx"]["response"])["differential"]:
            if d["icd10"] not in book.title and not resolver.valid(d["icd10"]): bad.append(f"{r['id']}: {d['icd10']} is not an official code")
        for n, a, b, how in r["codes"]:
            if how in ("picked", "category", "own category") and frozenset(rewrite.icdlook.key(n)) not in book.by_site: per[" ".join(rewrite.icdlook.key(n))].add(b)
            if how == "unsettled" and n in [d["name"] for d in json.loads(r["dx"]["response"])["differential"]]: bad.append(f"{r['id']}: {n} kept without a settled code")
    n2 = sum(len(v) > 1 for v in per.values()); print("codes: names picked", len(per), "with two different codes", n2)
    if n2 > 0.25 * len(per): bad.append("one name got different codes")
    for r in out:
        for n in r.get("repeats_removed") or []: gone[(r["id"], n)] += 1
        if r.get("why", "").startswith("error"): bad.append(f"{r['id']}: {r['why']}")
    print(len(jobs), "jobs", len(ok), "ok; null anchoring", sum(json.loads(r["dx"]["response"])["anchoring"] is None for r in ok), "of", sum(r["scenario"] == "none" for r in ok), "cases without a working diagnosis")
    print("list lengths", dict(collections.Counter(len(json.loads(r["dx"]["response"])["differential"]) for r in ok)))
    print("old repeats taken out:", list(gone)); print("drops", collections.Counter(re.sub(r"'[^']*'|\d+", "_", r.get("why", ""))[:90] for r in out if r["status"] != "ok").most_common(8))
    bad += repair_test(j, chunk)
    s = report.summary(out); report.show(s, "REPORT on the fake run")
    broken = [dict(r, status="drop", why="final: x") if i % 2 else r for i, r in enumerate(out)]
    if report.breaches(s) or not report.breaches(report.summary(broken)): bad.append("the stop limits do not work")
    print("RESULT", "FAILED\n" + "\n".join(bad[:15]) if bad else "OK"); return bad


if __name__ == "__main__":
    sys.exit(bool(main(sys.argv[1])))
