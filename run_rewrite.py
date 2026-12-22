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
import shutil; print("free disk GB", round(shutil.disk_usage("/kaggle/tmp" if os.path.isdir("/kaggle/tmp") else "/").free / 1e9), flush=True)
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
# ---- independent review: the two models do not fit together, so they take turns
import reviewer
ROUNDS_LOG = []
def swap(old, repo, file, folder, ctx, log, extra=()):
    old.terminate(); old.wait(); p = hf_hub_download(repo, file, local_dir=f"{TMP}/{folder}")
    sv, cp = llamabin.serve(p, NP, ctx, extra=("-ts", "1,1", *extra), log_path=f"{W}/{log}")
    print("now running", file, round((time.time() - T0) / 60, 1), "min", flush=True); return sv, cp
def each(f, xs):
    with ThreadPoolExecutor(NP) as ex: return list(ex.map(f, xs))
J = {j["key"]: j for j in jobs}
kept = lambda: [r for r in done if r["status"] == "ok"]
if kept() and (SMOKE or not FAILS):
    srv, comp = swap(srv, reviewer.REPO, reviewer.FILE, "reviewer", 3072, "llama_reviewer.log")
    ask = reviewer.make(comp)
    ctl = reviewer.controls([(J[r["id"]], r) for r in kept()], ask, 12 if SMOKE else 20); print("REVIEWER CONTROLS", json.dumps(ctl), flush=True)
    for k in ("other patient's flag refused", "general advice refused", "other patient's reason refused"):
        if ctl[k][1] >= 5 and ctl[k][0] < 0.8 * ctl[k][1]: fail(f"the reviewer is not reliable enough: {k} {ctl[k][0]}/{ctl[k][1]}")
    R1 = kept(); I1 = each(lambda r: reviewer.review_answer(J[r["id"]], r, ask), R1); todo = [(r, i) for r, i in zip(R1, I1) if i]
    ROUNDS_LOG.append({"answers": len(R1), "refused answers": len(todo), "refused parts": dict(collections.Counter(("no flag, but danger" if n is None and p == "flags" else "same disease twice" if p == "entry" else p) for _, i in todo for p, n, _w in i))})
    print("REVIEW 1", json.dumps(ROUNDS_LOG[-1]), flush=True)
    for r, i in todo: r["log"].append({"step": "reviewer", "problems": [w for _, _, w in i]}); r["review1"] = i
    if todo:
        srv, complete = swap(srv, REPO, name, "teacher", 8192, "llama_server.log", ("--jinja", "--reasoning-format", "deepseek"))
        each(lambda x: rewrite.revise(J[x[0]["id"]], x[0], x[1], llm), todo)
        srv, comp = swap(srv, reviewer.REPO, reviewer.FILE, "reviewer", 3072, "llama_reviewer.log"); ask = reviewer.make(comp)
        R2 = [r for r, _ in todo if r["status"] == "ok"]; I2 = each(lambda r: reviewer.review_answer(J[r["id"]], r, ask), R2); n = collections.Counter()
        for r, i in zip(R2, I2):                     # refused twice: a red flag is taken out, anything else drops the answer
            r["review2"] = i
            if not i: n["repaired and accepted"] += 1; continue
            fl = [k for p, k, _w in i if p == "flags" and k is not None]
            if len(fl) == len(i) and len(fl) < len(r["flag_detail"]): rewrite.drop_flags(J[r["id"]], r, fl); n["a red flag taken out"] += 1
            elif len(fl) == len(i) and ask(reviewer.NONE_REVIEW, reviewer.M.case_text(rewrite.official_case(J[r["id"]]["case"])), "Is there such a danger?", why=False)[0] == "NO":
                rewrite.drop_flags(J[r["id"]], r, fl); n["no red flag left, none needed"] += 1
            else: r.update(status="drop", why="reviewer, second time: " + i[0][2], held={"dx": r.pop("dx", None), "qt": r.pop("qt", None)}); n["dropped"] += 1
        ROUNDS_LOG.append(dict(n) | {"dropped during the repair": len(todo) - len(R2)}); print("REVIEW 2", json.dumps(ROUNDS_LOG[-1]), flush=True)
srv.terminate(); sec = time.time() - t1
with open(f"{W}/rewrite_final.jsonl", "w") as fo:
    for r in done: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
ok = [r for r in done if r["status"] == "ok"]
with open(f"{W}/train_pairs_armC.jsonl", "w") as fo:
    for r in ok:
        for k in ("dx", "qt"):
            if k in r: fo.write(json.dumps({**r[k], "meta": {"scenario": r["scenario"], "source": "armC-mg2-rewrite", "kind": r["kind"], "layout": r["layout"]}}, ensure_ascii=False) + "\n")
s = report.summary(done); report.show(s, "FINAL REPORT")
for x in report.breaches(s, final=True):
    if x not in stopped: fail(x)
s |= {"review": ROUNDS_LOG, "sec_per_job_wall": round(sec / max(1, len(done)), 1), "tok": dict(TOK), "total_min": round((time.time() - T0) / 60, 1),
      "reviews": collections.Counter(x["verdict"] for r in done for x in r["log"] if x["step"] == "review"), "flags_per_answer": collections.Counter(len(r.get("flag_detail") or []) for r in ok),
      "flag_kinds": collections.Counter(x["kind"] for r in ok for x in r["flag_detail"])}
json.dump(s, open(f"{W}/report.json", "w"), indent=1); print("SUMMARY_JSON " + json.dumps(s))
for r in done if SMOKE else done[:GATE] + done[GATE::12]:
    c = chunk[r["id"].split("#")[0]]
    print("RW " + json.dumps({k: r.get(k) for k in ("id", "kind", "scenario", "truth", "wd", "status", "why", "wd_dropped", "anchoring_kept", "repairs", "codes", "review1", "review2", "flag_detail", "old", "new", "log")} | {"case": c["hx"]}, ensure_ascii=False))
if any(r.get("why", "").startswith("error") for r in done): fail("a case raised an exception: " + next(r["why"] for r in done if r.get("why", "").startswith("error")))
print("SMOKE" if SMOKE else "FULL", "REWRITE RESULT:", "FAILED " + str(FAILS) if FAILS else "OK", flush=True)
