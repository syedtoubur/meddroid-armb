"""Free CPU test of the rewrite: real kept answers, FAKE teacher (it picks the clinicians' alternatives and copies case
sentences). It tests the code, not medical quality.   python test_harness.py records.json   (records.json: {recs, chunk})"""
import collections, copy, json, random, re, sys

import checks, metrics, resolver, rewrite
import meddroid_eval as M

ALL = []                                # every diagnosis name in the kept answers: the fake teacher's vocabulary


def fake(seed):
    rng = random.Random(seed)

    def llm(msgs, max_tokens, temp):
        t = msgs[0]["content"]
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
            if not r["repeats_removed"] and r["qt"]["response"] != next(x["old"]["qt"]["response"] for x in jobs if x["key"] == r["id"]): bad.append(f"{r['id']}: questions changed")
            if [x["text"] for x in q["questions"]] != [x["text"] for x in oldq["questions"]] or q["tests"] != oldq["tests"]: bad.append(f"{r['id']}: question text changed")
            if any(int(n) >= len(L) for x in q["questions"] for m in x["effects"].values() for n in m): bad.append(f"{r['id']}: effect points outside the list")
    for r in out:
        for n in r.get("repeats_removed") or []: gone[(r["id"], n)] += 1
        if r.get("why", "").startswith("error"): bad.append(f"{r['id']}: {r['why']}")
    print(len(jobs), "jobs", len(ok), "ok; null anchoring", sum(json.loads(r["dx"]["response"])["anchoring"] is None for r in ok), "of", sum(r["scenario"] == "none" for r in ok), "cases without a working diagnosis")
    print("list lengths", dict(collections.Counter(len(json.loads(r["dx"]["response"])["differential"]) for r in ok)))
    print("old repeats taken out:", list(gone)); print("drops", collections.Counter(re.sub(r"'[^']*'|\d+", "_", r.get("why", ""))[:90] for r in out if r["status"] != "ok").most_common(8))
    print("RESULT", "FAILED\n" + "\n".join(bad[:15]) if bad else "OK"); return bad


if __name__ == "__main__":
    sys.exit(bool(main(sys.argv[1])))
