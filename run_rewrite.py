# Phase 2 data on Kaggle T4 x2: the teacher (same MedGemma 2 file as before) rewrites its kept answers (rewrite.py).
# RW_SMOKE=1: 24 jobs covering every kind, full path, prints old/new answers and FAIL: lines. RW_SHARD / RW_NSHARD split the full run.
import collections, fnmatch, glob, hashlib, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

CODE = os.environ.get("CODE", "/kaggle/working/code"); sys.path.insert(0, CODE)
SMOKE = os.environ.get("RW_SMOKE", "1") == "1"
NP = 8; W = "/kaggle/working"; TMP = "/kaggle/tmp"; T0 = time.time(); FAILS = []
SHA = "9744ed7f"      # first digits of the teacher file used for the first data set
def fail(m): FAILS.append(m); print("FAIL:", m, flush=True)
def find(p): return sorted(glob.glob(f"/kaggle/input/**/{p}", recursive=True))
import rewrite, llamabin, icdlook
print("official ICD entries", len(icdlook.book().docs), flush=True)     # needs meddroid-icd10cm-2027-official-index-cpu as an input

chunk = {c["id"]: c for f in find("chunk.jsonl") for c in (json.loads(l) for l in open(f) if l.strip())}
recs = {}
for f in find("armB_records.jsonl"):
    for l in open(f):
        if l.strip():
            r = json.loads(l); recs.setdefault(r["id"], r)
cleanup = json.load(open(f"{CODE}/wd_cleanup.json"))
jobs = rewrite.plan([recs[i] for i in sorted(recs)], chunk, cleanup)
print("jobs", collections.Counter((j["kind"], j["case"]["scenario"]) for j in jobs), flush=True)
if sum(j["kind"] == "original" for j in jobs) != 351: fail("expected 351 kept answers")
if SMOKE:
    sup = lambda j: json.loads(j["old"]["dx"]["response"])["anchoring"]["supported"]
    n = lambda j: len(json.loads(j["old"]["dx"]["response"])["differential"])
    O = [j for j in jobs if j["kind"] == "original"]; S = lambda s: [j for j in O if j["case"]["scenario"] == s and not j["wd_dropped"]]
    groups = [[j for j in S("none") if n(j) == 3][:1], [j for j in S("none") if n(j) == 4][:1], [j for j in S("wrong") if sup(j)][:2], [j for j in S("wrong") if not sup(j)][:3],
              S("right")[:3], [j for j in O if j["wd_dropped"]][:2], [j for j in jobs if j["key"].endswith("twin-right")][:2], [j for j in jobs if j["key"].endswith("twin-wrong")][:2]]
    jobs = [j for g in groups for j in g]
    seen = {j["key"] for j in jobs}                      # + 8 more ordinary answers, to see how often "none" is used
    jobs += [j for j in O if j["key"] not in seen][20:28]
else:
    jobs = jobs[int(os.environ.get("RW_SHARD", "0"))::int(os.environ.get("RW_NSHARD", "1"))]
GATE = 24        # full run: the first 24 answers are the small test; stop there if they are not good enough
if not SMOKE:
    import random
    random.Random(7).shuffle(jobs)
print("to do", len(jobs), flush=True)

from huggingface_hub import hf_hub_download, list_repo_files
REPO = "unsloth/medgemma-2-26B-A4B-it-GGUF"
name = sorted(f for f in list_repo_files(REPO) if fnmatch.fnmatch(os.path.basename(f), "*UD-Q4_K_XL*.gguf") and "mmproj" not in f.lower())[0]
gguf = hf_hub_download(REPO, name, local_dir=f"{TMP}/teacher")
h = hashlib.sha256()
with open(gguf, "rb") as fo:
    for ch in iter(lambda: fo.read(1 << 24), b""): h.update(ch)
print("teacher", name, h.hexdigest(), flush=True)
if not h.hexdigest().startswith(SHA): fail("not the same teacher file as the first data set")
srv, complete = llamabin.serve(gguf, NP, 8192, extra=("-ts", "1,1", "--jinja", "--reasoning-format", "deepseek"), log_path=f"{W}/llama_server.log")
print("server up", round(time.time() - T0), "s", flush=True)
TOK = collections.Counter()
def llm(messages, max_tokens, temperature):
    j = complete.chat(messages, max_tokens, temperature)
    ch = (j.get("choices") or [{}])[0]; TOK["calls"] += 1; TOK["hit_limit"] += ch.get("finish_reason") == "length" and max_tokens > 50
    return re.sub(r"<think>.*?</think>|<\|channel\|>.*?<\|message\|>", "", (ch.get("message") or {}).get("content") or "", flags=re.S)

REC = f"{W}/rewrite_records.jsonl"; lock = threading.Lock(); t1 = time.time()
def work(j):
    r = rewrite.rewrite_case(j, llm)
    with lock, open(REC, "a") as fo: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    return r
import report
done, stopped = [], []
def run_batch(js):
  """Runs the jobs; every 40 answers the report's limits are checked and the rest is cancelled when one is crossed."""
  with ThreadPoolExecutor(NP) as ex:
    fs = [ex.submit(work, j) for j in js]
    for f in as_completed(fs):
        if f.cancelled(): continue
        r = f.result(); done.append(r)
        print(f"[{len(done)}/{len(jobs)}] {r['id']} {r['scenario']} {r['status']} calls={r['calls']} {r['seconds']}s {'+'.join(x['part'] for x in r['repairs'])} {r.get('why','')[:300]}", flush=True)
        if len(done) % 40 == 0 and not stopped:
            stopped.extend(report.breaches(report.summary(done)))
            if stopped: [x.cancel() for x in fs]
run_batch(jobs[:GATE])
s = report.summary(done); report.show(s, "GATE (first answers)")
stopped.extend(x for x in report.breaches(s) if x not in stopped)
if stopped: fail("stopped to save GPU time: " + "; ".join(stopped))
elif not SMOKE:
    run_batch(jobs[GATE:])
    if stopped: fail(f"stopped after {len(done)} answers to save GPU time: " + "; ".join(stopped))
if SMOKE:                 # small test only: how the teacher settles every old code the word check could not confirm (read by hand afterwards)
    import resolver; todo = {}
    for i in sorted(recs):
        if recs[i]["status"] == "ok":
            for d in json.loads(recs[i]["dx"]["response"])["differential"]:
                if not resolver.check(d["name"], d["icd10"])[0]: todo.setdefault((d["name"], d["icd10"]), chunk[i])
    def one_code(x):
        (n, o), c = x; d = {"name": n, "icd10": o}; r = {"calls": 0, "log": [], "codes": [], "_code_ok": set()}
        rewrite.settle_code(c, d, c["hx"], llm, r); return r["codes"][-1]
    with ThreadPoolExecutor(NP) as ex:
        for x in ex.map(one_code, todo.items()): print("CODE " + json.dumps(x, ensure_ascii=False))
srv.terminate(); sec = time.time() - t1
ok = [r for r in done if r["status"] == "ok"]
with open(f"{W}/train_pairs_armC.jsonl", "w") as fo:
    for r in ok:
        for k in ("dx", "qt"):
            if k in r: fo.write(json.dumps({**r[k], "meta": {"scenario": r["scenario"], "source": "armC-mg2-rewrite", "kind": r["kind"], "layout": r["layout"]}}, ensure_ascii=False) + "\n")
s = report.summary(done); report.show(s, "FINAL REPORT")
for x in report.breaches(s, final=True):
    if x not in stopped: fail(x)
s |= {"sec_per_job_wall": round(sec / max(1, len(done)), 1), "tok": dict(TOK), "total_min": round((time.time() - T0) / 60, 1),
      "reviews": collections.Counter(x["verdict"] for r in done for x in r["log"] if x["step"] == "review"), "flags_per_answer": collections.Counter(len(r.get("flag_detail") or []) for r in ok),
      "flag_kinds": collections.Counter(x["kind"] for r in ok for x in r["flag_detail"])}
json.dump(s, open(f"{W}/report.json", "w"), indent=1); print("SUMMARY_JSON " + json.dumps(s))
for r in done if SMOKE else done[:GATE] + done[GATE::12]:
    c = chunk[r["id"].split("#")[0]]
    print("RW " + json.dumps({k: r.get(k) for k in ("id", "kind", "scenario", "truth", "wd", "status", "why", "wd_dropped", "anchoring_kept", "repairs", "flag_detail", "old", "new", "log")} | {"case": c["hx"]}, ensure_ascii=False))
if any(r.get("why", "").startswith("error") for r in done): fail("a case raised an exception: " + next(r["why"] for r in done if r.get("why", "").startswith("error")))
print("SMOKE" if SMOKE else "FULL", "REWRITE RESULT:", "FAILED " + str(FAILS) if FAILS else "OK", flush=True)
