"""Free CPU test of a round: real patients, FAKE armD and FAKE teacher. It tests the code, not medical quality.   python test_round.py round1_cases.json pairs.jsonl"""
import collections, json, random, re, sys, zlib

import checks, round_lib as L, test_harness
import meddroid_eval as M
from armb import official_case


def teacher(seed):
    old, rng, n = test_harness.fake(seed), random.Random(seed), collections.Counter()

    def llm(msgs, mt, temp):
        t = msgs[0]["content"]
        if "Write the evidence for it" not in t: return old(msgs, mt, temp)
        n["fill"] += 1
        names = re.findall(r"^\d\. (.+)$", t.split("DIAGNOSES", 1)[1].split("\n\nRULES", 1)[0], re.M)
        case = t.split("\nCASE\n", 1)[1].split("\n\nReply with JSON", 1)[0]
        case, _, wd = case.partition("\nDoctor's working diagnosis: ")
        S = [s for s in re.split(r"(?<=[.!?])\s+", case) if len(s.split()) >= 6] or [case]
        S = (S * 6)[:6]
        o = {"facts": [{"id": f"f{i+1}", "text": " ".join(s.split()[:9 - (i % 2)]).rstrip(".,;:"), "source": "History"} for i, s in enumerate(S)],
             "differential": [{"name": x, "icd10": "R69", "likelihood": 60 - 10 * i, "facts": [f"f{i+1}", "f1"], "against": " ".join(S[i].split()[i % 3:14 + i % 3])} for i, x in enumerate(names)]}
        if n["fill"] == 1 and seed % 4 == 0: o["differential"][1]["facts"] = ["f99"]           # a mistake that must be sent back
        if n["fill"] == 1 and seed % 4 == 1: o["differential"].reverse()
        if n["fill"] == 1 and wd: o["facts"][2]["text"] = "Working diagnosis is " + wd                # the doctor's opinion given as a fact
        if seed % 4 == 2: o["differential"][3]["against"] = o["differential"][1]["against"]        # always the same sentence twice, numbers in the wrong order,
        if seed % 4 == 2: o["differential"][0]["likelihood"], o["differential"][4]["likelihood"] = 5, 65
        if seed % 4 == 3: o["differential"][2]["against"] = "Consistent with everything seen on Mars yesterday"      # or words that are not in the case
        return json.dumps(o)
    return llm


def main(path, pairs):
    d = json.load(open(path)); learn, exam, bad = d["learn"], d["exam"], []
    A = {c["id"] for c in learn}; B = {c["id"] for c in exam}
    if A & B or len(A) != len(learn) or len(B) != len(exam): bad.append("a patient is in both groups or twice")
    if {c["disease"] for c in learn} != {c["disease"] for c in exam}: bad.append("diseases differ between learning and exam")
    pool = sorted({c["truth_norm"] for c in learn}); test_harness.ALL.extend(pool)
    lab = lambda a, b: "SAME" if L.key(a) == L.key(b) else "CATEGORY" if set(L.key(b).split()) < set(L.key(a).split()) else "NO"
    n, how, out = collections.Counter(), collections.Counter(), []; sc = collections.Counter(c["scenario"] for c in learn); print("working diagnosis", dict(sc))
    for c in learn + exam:
        if (c["wd"] is None) != (c["scenario"] == "none") or (c["scenario"] == "right" and c["wd"] != c["truth_norm"]) or (c["scenario"] == "wrong" and lab(c["truth_norm"], c["wd"]) != "NO"): bad.append(f"{c['id']}: working diagnosis {c['wd']}")
    for i, c in enumerate(learn):
        rng = random.Random(i); tries = []
        for k in range(4):
            t = rng.sample(pool, 5)
            if rng.random() < .3: t[rng.randrange(5)] = c["truth_norm"]
            if rng.random() < .4: t[3] = t[0]
            if c["wd"] and rng.random() < .8: t[0] = c["wd"]                       # what armE does: it repeats the doctor's diagnosis on top
            tries.append(t)
        cut = '{"differential":[' + ",".join('{"name":%s,"icd10":"A"' % json.dumps(x) for x in tries[0])
        if L.names_of(cut) != tries[0]: bad.append(f"{c['id']}: names not read back")
        s = L.settle_names(c, tries, lab); how[s["how"]] += 1; N = s["names"]
        if c["wd"] and (N.count(c["wd"]) != 1 or (N[0] == c["wd"]) != (c["scenario"] == "right")): bad.append(f"{c['id']}: place of the working diagnosis {N}")
        if L.key(N[0]) != L.key(c["truth_norm"]): bad.append(f"{c['id']}: right disease not on top")
        if any(checks.same_disease(N[a], N[b]) for a in range(len(N)) for b in range(a)): bad.append(f"{c['id']}: same disease twice {N}")
        if any(x not in {y for t in tries for y in t} | {c["wd"]} for x in N[1:]): bad.append(f"{c['id']}: a name armD never wrote")
        job, r = L.make_answer(c, s, teacher(i)); out.append(r); n[r["status"]] += 1
        if r["status"] != "ok":
            n[re.sub(r"'[^']*'|\"[^\"]*\"|\d+", "_", r["why"])[:80]] += 1
            if r["why"].startswith("error"): bad.append(f"{c['id']}: {r['why']}")
            continue
        a = json.loads(r["dx"]["response"]); D = a["differential"]; n["teacher names"] += L.left_names(r)
        if L.key(D[0]["name"]) != L.key(c["truth_norm"]): bad.append(f"{c['id']}: right disease not first in the final answer")
        if [x["name"] for x in D if x["working"]] != ([c["wd"]] if c["wd"] else []) or D[0]["working"] != (c["scenario"] == "right"): bad.append(f"{c['id']}: working diagnosis rule")
        if (a["anchoring"] or {}).get("supported") is not {"none": None, "right": True, "wrong": False}[c["scenario"]]: bad.append(f"{c['id']}: verdict")
        if any("orking diagnosis" in f["text"] for f in a["facts"]): bad.append(f"{c['id']}: the doctor's opinion is given as a fact")
        n["kept " + c["scenario"]] += 1
        if len({x["name"].lower() for x in D}) < len(D): bad.append(f"{c['id']}: repeated name")
        if r["dx"]["prompt"] != L.prompt_of(c): bad.append(f"{c['id']}: prompt differs from the exam prompt format")
        if len({x["against"] for x in D}) < len(D) or any("Mars" in x["against"] for x in D): bad.append(f"{c['id']}: a refused sentence is still there")
        if [x["likelihood"] for x in D] != sorted((x["likelihood"] for x in D), reverse=True): bad.append(f"{c['id']}: likelihood order")
        if checks.roundtrip(official_case(c), r["dx"]["response"], checks.DUMMY_QT)[1]: bad.append(f"{c['id']}: official validator")
    print("names", dict(how)); print("answers", dict(n))
    if n["ok"] < .9 * len(learn): bad.append(f"only {n['ok']} of {len(learn)} fake answers kept")
    P = [json.loads(x) for x in open(pairs) if x.strip()]; R = L.replay(P); sup = collections.Counter((json.loads(p["response"])["anchoring"] or {}).get("supported") for p in R if p["kind"] == "dx")
    print("replay", len(R), collections.Counter(p["kind"] for p in R), dict(sup))
    if None in sup or len(R) != 150: bad.append("replay set")
    print("RESULT", "FAILED\n" + "\n".join(bad[:15]) if bad else "OK"); return bad


if __name__ == "__main__":
    sys.exit(bool(main(*sys.argv[1:3])))
