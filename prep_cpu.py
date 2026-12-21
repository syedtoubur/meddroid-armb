# CPU prep: W1 case selection, data-quality report on Notebook A's pilot pairs, harness plumbing test with a stub model.
import os, sys, glob, json, random, subprocess, collections
CODE = os.environ.get("CODE", "/kaggle/working/code"); sys.path.insert(0, CODE)
FAILS = []
def find(p): return sorted(glob.glob(f"/kaggle/input/**/{p}", recursive=True))
data = os.path.dirname(find("train.parquet")[0])
r = subprocess.run([sys.executable, f"{CODE}/select_cases.py", "--train", f"{data}/train.parquet", "--val", f"{data}/val.parquet",
                    "--test", f"{data}/test.parquet", "--n", os.environ.get("PREP_N", "700"), "--out", "/kaggle/working/chunk.jsonl"], cwd=CODE, capture_output=True, text=True)
print(r.stdout, r.stderr[-3000:])
if r.returncode: FAILS.append("select_cases failed")
cases = [json.loads(l) for l in open("/kaggle/working/chunk.jsonl")]
if len(cases) != int(os.environ.get("PREP_N", "700")): FAILS.append(f"selected {len(cases)} cases")
for c in random.Random(1).sample(cases, 8):
    print("CASE_SAMPLE", json.dumps({"id": c["id"], "truth": c["truth"], "truth_norm": c["truth_norm"], "scenario": c["scenario"], "wd": c["wd"],
          "alts": [a["name"] for a in c["alternatives"]], "cc": c["cc"][:160], "article_head": c["article"][:100]}, ensure_ascii=False))
pp = find("train_json_pairs.jsonl")
print("pilot pair files:", pp)
if pp:
    r = subprocess.run([sys.executable, f"{CODE}/quality_report.py", "--pairs", pp[0], "--train", f"{data}/train.parquet", "--name", "Notebook A pilot (72 pairs)"],
                       cwd=CODE, capture_output=True, text=True)
    print(r.stdout[-20000:], r.stderr[-3000:])
    if r.returncode: FAILS.append("quality_report failed")
else:
    FAILS.append("pilot pairs not attached")
import armb
stub = lambda msgs, mt, t: '{"differential":[{"name":"Other","icd10":"R69","likelihood":50,"facts":["f1"],"against":"x","working":false}],"redFlags":[],"facts":[{"id":"f1","text":"x"}]}'
rec = armb.gen_case(cases[0], stub)
print("STUB_RECORD", json.dumps(rec)[:1200])
if rec["status"] != "drop" or not 2 <= rec["calls"] <= 6: FAILS.append("stub harness did not behave as expected")
print("PRIVILEGED_DX_SAMPLE\n" + armb.privileged_dx(cases[0])[:2000])
print("PREP RESULT:", "FAILED " + str(FAILS) if FAILS else "OK")
