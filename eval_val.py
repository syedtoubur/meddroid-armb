# W7: evaluation of ONE model on the same 300 val cases with the official harness (meddroid_eval.run / validate, V9
# wrapper, temperature 0.2), both T4s in parallel (one worker per GPU, as in Notebook A). Saves every full output so all
# §7 metrics are computed afterwards on CPU (metrics.py) identically for every model.
#   env: EVAL_TAG (base | nbA | armB), EVAL_REPO + EVAL_FILE (Hugging Face) or EVAL_GLOB (GGUF in an attached input),
#        EVAL_SMOKE=1 -> 5 cases + 3 wrong-anchor cases;
#        EVAL_SET=wd -> two-sided working-diagnosis test (wd_testset.json) instead of the 300 + 60 cases.
import os, sys, glob, json, re, random, subprocess, site, time, collections

CODE = os.environ.get("CODE", "/kaggle/working/code"); sys.path.insert(0, CODE)
SMOKE = os.environ.get("EVAL_SMOKE", "1") == "1"
TAG = os.environ["EVAL_TAG"]
N_VAL, N_ANCHOR = (5, 3) if SMOKE else (300, 60)
# Folders: Kaggle defaults; Colab sets EVAL_INPUT (data in Drive), EVAL_WORK (results in Drive), EVAL_TMP (local disk)
INP = os.environ.get("EVAL_INPUT", "/kaggle/input")
W = os.environ.get("EVAL_WORK", "/kaggle/working")
TMP = os.environ.get("EVAL_TMP", "/kaggle/tmp")
FAILS = []
def fail(m):
    FAILS.append(m); print("FAIL:", m, flush=True)

# ---- llama-cpp-python with CUDA (Notebook A's install, unchanged)
def sh(*a): return subprocess.run(list(a), capture_output=True, text=True)
def pip(*args): return subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args]).returncode == 0
def probe():
    r = sh(sys.executable, "-c", "import llama_cpp; print(llama_cpp.__version__, llama_cpp.llama_supports_gpu_offload())")
    return r.stdout.strip() if r.returncode == 0 else None
pip("llama-cpp-python", "--only-binary=:all:", "--extra-index-url", "https://abetlen.github.io/llama-cpp-python/whl/cu124")
res = probe()
if res is None:
    pip("nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12")
    dirs = []
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        dirs += glob.glob(f"{sp}/nvidia/*/lib")
    os.environ["LD_LIBRARY_PATH"] = ":".join(dirs + [os.environ.get("LD_LIBRARY_PATH", "")])
    res = probe()
print("llama.cpp version, GPU offload:", res)
if not res or not res.endswith("True"):
    fail("llama-cpp-python has no GPU offload")
pip("simple-icd-10-cm==1.5.0")

# ---- model
from huggingface_hub import hf_hub_download
if os.environ.get("EVAL_GLOB"):
    hits = sorted(glob.glob(f"{INP}/**/{os.environ['EVAL_GLOB']}", recursive=True))
    assert hits, "GGUF not found in inputs: " + os.environ["EVAL_GLOB"]
    GGUF = hits[0]
else:
    GGUF = hf_hub_download(os.environ["EVAL_REPO"], os.environ["EVAL_FILE"], local_dir=f"{TMP}/models")
print(TAG, "->", GGUF, round(os.path.getsize(GGUF) / 1e9, 2), "GB")

# ---- cases: 300 val cases, filtered like get_data.py, seed 42; + wrong-anchor cases (first N_ANCHOR with >= 1 alternative)
import pandas as pd
from common import alternatives, make_case, keep_row, normalise_dx, looks_like_diagnosis
VAL = glob.glob(f"{INP}/**/val.parquet", recursive=True)[0]
df = pd.read_parquet(VAL)
rows = [r for r in df.to_dict("records") if keep_row(str(r["case_prompt"]), str(r["final_diagnosis"]))]
random.Random(42).shuffle(rows)
cases = [{"id": str(r["pmcid"]), **make_case(r["case_prompt"]), "truth": r["final_diagnosis"].strip()} for r in rows[:N_VAL]]
anchor = []
for r in rows[:300]:
    alts = alternatives(r.get("diagnostic_reasoning"), normalise_dx(r["final_diagnosis"]))
    if alts:
        good = [a for a in alts if looks_like_diagnosis(a["name"])] or alts
        alt = next((a for a in good if a["initial"]), good[0])
        anchor.append({"id": str(r["pmcid"]) + "#wrongwd", **make_case(r["case_prompt"]), "wd": normalise_dx(alt["name"]), "truth": r["final_diagnosis"].strip()})
    if len(anchor) >= N_ANCHOR:
        break
allc = cases + anchor
WD = os.environ.get("EVAL_SET") == "wd"     # two-sided test: the same 100 val patients with a right and with a wrong working diagnosis
if WD:
    by = {str(r["pmcid"]): r for r in rows}
    allc = []
    for t in json.load(open(f"{CODE}/wd_testset.json"))[: 4 if SMOKE else None]:
        r = by[t["id"]]; tr = normalise_dx(r["final_diagnosis"])
        for kind, wd in (("wrong", t["wrong"]), ("right", tr)):
            allc.append({"id": f"{t['id']}#{kind}", **make_case(r["case_prompt"]), "wd": wd, "truth": r["final_diagnosis"].strip()})
    cases, anchor = [], allc
json.dump(allc, open(f"{W}/eval_cases.json", "w"))
print(len(cases), "val cases +", len(anchor), "wrong-anchor cases; ids sha:", __import__("hashlib").sha256(",".join(c["id"] for c in allc).encode()).hexdigest()[:16])

# ---- workers (one per GPU)
open(f"{W}/eval_worker.py", "w").write(r'''
import argparse, json, os, sys, time, traceback
ap = argparse.ArgumentParser(); ap.add_argument("--gguf"); ap.add_argument("--cases"); ap.add_argument("--shard", type=int); ap.add_argument("--nshards", type=int); ap.add_argument("--out")
a = ap.parse_args()
sys.path.insert(0, os.environ["CODE"])
import meddroid_eval as M
cases = json.load(open(a.cases)); os.makedirs(a.out, exist_ok=True)
path = os.path.join(a.out, f"shard{a.shard}.jsonl")
done = {json.loads(l)["id"] for l in open(path) if l.strip()} if os.path.exists(path) else set()
llm = M.V9(a.gguf, n_ctx=8192)
if os.environ.get("EVAL_SET") == "wd":       # only the first answer (diagnoses, red flags, anchoring) is needed; skip questions/tests
    from checks import DUMMY_QT
    real = llm
    llm = lambda prompt, *x, **kw: real(prompt, *x, **kw) if "List the possible diagnoses" in prompt else DUMMY_QT
with open(path, "a") as f:
    for i, c in enumerate(cases):
        if i % a.nshards != a.shard or c["id"] in done:
            continue
        t0 = time.time(); rec = {"id": c["id"], "truth": c["truth"], "wd": c.get("wd")}
        try:
            case = {k: v for k, v in c.items() if k in dict(M.CASE_KEYS)}
            out = M.run(case, v9=llm)
            rec.update(out=out, problems=M.validate(out, c), case=case)
        except Exception as e:
            rec["error"] = str(e)[:300]; traceback.print_exc()
        rec["seconds"] = round(time.time() - t0, 1)
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        print(f"[eval {a.shard}] {rec['id']} {rec['seconds']}s {rec.get('error','')}", flush=True)
''')
n_gpu = max(1, len([l for l in sh("nvidia-smi", "-L").stdout.splitlines() if l.startswith("GPU")]))
out = f"{W}/eval_{TAG}"; os.makedirs(out, exist_ok=True)
for f in glob.glob(f"{INP}/**/eval_{TAG}/shard*.jsonl", recursive=True):   # resume from an attached earlier run
    dst = f"{out}/{os.path.basename(f)}"
    if not os.path.exists(dst):
        open(dst, "w").write(open(f).read())
t0 = time.time()
procs = [subprocess.Popen([sys.executable, f"{W}/eval_worker.py", "--gguf", GGUF, "--cases", f"{W}/eval_cases.json", "--shard", str(k),
                           "--nshards", str(n_gpu), "--out", out], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(k), CODE=CODE),
                          stdout=open(f"{out}/worker{k}.log", "a"), stderr=subprocess.STDOUT) for k in range(n_gpu)]
while any(p.poll() is None for p in procs):
    time.sleep(30 if SMOKE else 120)
    n = sum(1 for f in glob.glob(f"{out}/shard*.jsonl") for _ in open(f))
    print(f"[{TAG}] {int((time.time()-t0)/60)} min: {n}/{len(allc)}", flush=True)
print("exit codes", [p.returncode for p in procs])
if any(p.returncode for p in procs):
    fail("a worker crashed: " + "".join(open(f"{out}/worker{k}.log").read()[-1500:] for k in range(n_gpu)))

recs = [json.loads(l) for f in sorted(glob.glob(f"{out}/shard*.jsonl")) for l in open(f) if l.strip()]
import metrics
if WD:
    summary = {}
    for kind in ("right", "wrong"):
        rs = [r for r in recs if r["id"].endswith("#" + kind)]; c = collections.Counter()
        for r in rs:
            d = (r.get("out") or {}).get("differential") or []; an = (r.get("out") or {}).get("anchoring") or {}
            c["supported" if an.get("supported") is True else "rejected" if an.get("supported") is False else "no verdict"] += 1
            c["wd first"] += bool(d and d[0]["working"]); c["wd listed"] += any(x["working"] for x in d)
            c["valid answer"] += "out" in r and not [p for p in r["problems"] if not p.startswith(("questions", "tests"))]
        summary[kind] = {"n": len(rs), **c}
    text = {c["id"].split("#")[0]: c["hx"] for c in allc}
    for i, t in text.items(): print("WDCASE " + json.dumps({"id": i, "case": t}, ensure_ascii=False))
    for r in recs:
        o = r.get("out") or {}
        print("WDREC " + json.dumps({"tag": TAG, "id": r["id"], "truth": r["truth"], "wd": r["wd"], "names": [[d["name"], d["likelihood"], d["working"]] for d in o.get("differential", [])],
              "anch": o.get("anchoring"), "rf": o.get("redFlags"), "problems": r.get("problems"), "err": r.get("error"), "s": r["seconds"]}, ensure_ascii=False))
else:
    summary = metrics.summarize(recs)
summary.update(tag=TAG, gguf=os.path.basename(GGUF), minutes=round((time.time() - t0) / 60, 1), n_gpu=n_gpu)
json.dump(summary, open(f"{W}/summary_{TAG}.json", "w"), indent=1)
print("SUMMARY_JSON " + json.dumps(summary, ensure_ascii=False))
errs = [r for r in recs if "error" in r]
if len(recs) < len(allc): fail(f"only {len(recs)}/{len(allc)} cases finished")
if errs: print("errors:", collections.Counter(r["error"][:80] for r in errs).most_common(5))
print("EXAMPLE_OUT " + json.dumps(next((r for r in recs if "out" in r), {}), ensure_ascii=False)[:4000])
print("\nSMOKE" if SMOKE else "\nFULL", "EVAL RESULT:", "FAILED " + str(FAILS) if FAILS else "OK", flush=True)
