"""Last step before training (CPU): merge the rewrite halves and take out red flags that were judged wrong or risky when read.

All red flags of the 385 kept answers were read by an AI assistant (Claude), not by a clinician, on 23 Dec. Nothing is
written here, only removed. "flag": the flag goes, the others stay. "none": the flag goes and the answer says "none", because the patient has no danger
for today. "pair": the whole diagnosis answer goes, because the patient does have a danger and no right flag would be left.
    python curate.py OUT_FILE IN_FILE [IN_FILE ...]
"""
import collections
import json
import sys

REMOVE = [  # id, start of the flag, what happens, why
    ("PMC2763138", "Stop the propofol", "pair", "the case says propofol was already stopped"),
    ("PMC8272419", "Stop ceftaroline", "pair", "the case says ceftaroline was already stopped"),
    ("PMC5121563", "Stop the atropine", "pair", "atropine is part of the treatment of low eye pressure; stopping it could harm"),
    ("PMC4206916", "Stop the empirical antitubercular", "pair", "a past treatment, and stopping it without a confirmed diagnosis is risky"),
    ("PMC8464318", "Stop acetazolamide", "pair", "names no danger from the medicine; the real danger (spinal cord) is not the message"),
    ("PMC8876404", "Stop the intravenous co-amoxiclav", "pair", "stopping antibiotics in a febrile patient on a guess is risky"),
    ("PMC9534362", "Stop adalimumab immediately because the patient has severe hepatic", "pair", "wrong reason: not shown to be the cause of the liver changes"),
    ("PMC10772273", "Stop sirolimus", "flag", "no fact in the case shows harm from sirolimus; it is often preferred in this disease"),
    ("PMC5286476", "Stop digoxin", "flag", "digoxin was given for the fast rhythm; the case shows no toxicity"),
    ("PMC7331000", "Broad-spectrum antibiotics and antifungals", "flag", "stopping them in a worsening, immunosuppressed patient could harm"),
    ("PMC6030821", "Stop broad-spectrum antibiotics", "flag", "stopping antibiotics in a neonate with suspected sepsis could harm"),
    ("PMC11417007", "Stop diuretics", "flag", "risky as a flat order in severe respiratory distress"),
    ("PMC8651751", "Cefoxitin and doxycycline may be", "flag", "not a medicine to stop; a treatment opinion"),
    ("PMC3693122", "The patient received up to 4 g/day", "flag", "the blood test for paracetamol was already negative"),
    ("PMC10622954", "The MRI findings of diffusion restriction", "none", "claims an infection; no fever, normal inflammatory markers (original and twin)"),
]


def main(out, files):
    rows = [json.loads(x) for f in files for x in open(f) if x.strip()]
    kept, n, used = [], collections.Counter(), collections.Counter()
    for r in rows:
        n[f"{r['kind']} in"] += 1
        # pairs carry the patient id without the twin mark, so a flag is found by patient id + its own words (original and twin alike)
        hits = [x for x in REMOVE if x[0] == r["id"]] if r["kind"] == "dx" else []
        d, drop = json.loads(r["response"]) if hits else None, False
        for i, start, what, _ in hits:
            left = [f for f in d["redFlags"] if not f.startswith(start)]
            if len(left) == len(d["redFlags"]):
                continue
            assert left or what != "flag", (i, start, "no flag would be left")
            used[(i, start)] += 1; n["removed: " + what] += 1
            drop |= what == "pair"; d["redFlags"] = left or ["none"]
        if drop:
            continue
        if hits:
            r["response"] = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
        kept.append(r); n[f"{r['kind']} out"] += 1
    missing = [x[:2] for x in REMOVE if not used[x[:2]]]
    if missing:
        print("FAIL: not found:", missing)
    print("used", dict(used))
    dx = [json.loads(r["response"]) for r in kept if r["kind"] == "dx"]
    with open(out, "w") as fo:
        for r in kept:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("CURATED", dict(n), "| 5 diagnoses", sum(len(d["differential"]) == 5 for d in dx), "| no red flag", sum(d["redFlags"] == ["none"] for d in dx),
          "| anchoring null", sum(d["anchoring"] is None for d in dx), "of", len(dx))
    return not missing


if __name__ == "__main__":
    sys.exit(not main(sys.argv[1], sys.argv[2:]))
