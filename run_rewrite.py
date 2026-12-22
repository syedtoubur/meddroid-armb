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
import rewrite, llamabin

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
done = []
def run_batch(js):
  with ThreadPoolExecutor(NP) as ex:
    for f in as_completed([ex.submit(work, j) for j in js]):
        r = f.result(); done.append(r)
        print(f"[{len(done)}/{len(jobs)}] {r['id']} {r['scenario']} {r['status']} calls={r['calls']} {r['seconds']}s {r.get('why','')[:300]}", flush=True)
run_batch(jobs[:GATE])
okg = [r for r in done if r["status"] == "ok"]; none = sum(not r.get("flag_detail") for r in okg)
print(f"GATE: {len(okg)}/{len(done)} passed, {none} without a red flag, 5 diagnoses in {sum(len(r['new']['differential']) == 5 for r in okg)}", flush=True)
if len(okg) < 0.75 * len(done) or none > 0.5 * len(okg) or any(r.get("why", "").startswith("error") for r in done):
    fail("the first answers are not good enough; full run stopped to save GPU time")
elif not SMOKE:
    run_batch(jobs[GATE:])
srv.terminate(); sec = time.time() - t1
ok = [r for r in done if r["status"] == "ok"]
# the two habits every training answer must show: different diagnoses, and null when there is no working diagnosis to check
from checks import same_disease
def _final(r): return json.loads(r["dx"]["response"])
rep = [r["id"] for r in ok if len({d["name"].lower() for d in _final(r)["differential"]}) < len(_final(r)["differential"])]
fam = [r["id"] for r in ok if any(same_disease(a["name"], b["name"]) for i, a in enumerate(_final(r)["differential"]) for b in _final(r)["differential"][:i])]
nul = [r["id"] for r in ok if (_final(r)["anchoring"] is None) != (r["scenario"] == "none")]
if rep: fail(f"repeated diagnosis in {rep[:5]}")
if nul: fail(f"anchoring must be null exactly when there is no working diagnosis: {nul[:5]}")
print(f"HABITS: {len(ok)} answers, same-disease pairs left (both needed) {len(fam)}, 5 diagnoses in {sum(len(_final(r)['differential']) == 5 for r in ok)}, old repeats taken out {sum(len(r.get('repeats_removed') or []) for r in done)}", flush=True)
with open(f"{W}/train_pairs_armC.jsonl", "w") as fo:
    for r in ok:
        for k in ("dx", "qt"):
            if k in r: fo.write(json.dumps({**r[k], "meta": {"scenario": r["scenario"], "source": "armC-mg2-rewrite", "kind": r["kind"], "layout": r["layout"]}}, ensure_ascii=False) + "\n")
print("SUMMARY_JSON " + json.dumps({"jobs": len(done), "ok": len(ok), "sec_per_job_wall": round(sec / max(1, len(done)), 1), "tok": dict(TOK),
      "by": {f"{k}/{s}": f"{sum(r['status']=='ok' for r in done if (r['kind'],r['scenario'])==(k,s))}/{sum((r['kind'],r['scenario'])==(k,s) for r in done)}" for k, s in sorted({(r["kind"], r["scenario"]) for r in done})},
      "drops": collections.Counter(r.get("why", "")[:60] for r in done if r["status"] != "ok").most_common(12),
      "reviews": collections.Counter(x["verdict"] for r in done for x in r["log"] if x["step"] == "review"), "no_red_flag": sum(r.get("flag_detail") == [] for r in ok), "flags_per_answer": collections.Counter(len(r.get("flag_detail") or []) for r in ok),
      "flag_kinds": collections.Counter(x["kind"] for r in ok for x in r["flag_detail"]), "total_min": round((time.time() - T0) / 60, 1)}))
for r in done if SMOKE else done[:GATE] + done[GATE::12]:
    c = chunk[r["id"].split("#")[0]]
    print("RW " + json.dumps({k: r.get(k) for k in ("id", "kind", "scenario", "truth", "wd", "status", "why", "wd_dropped", "anchoring_kept", "flag_detail", "old", "new", "log")} | {"case": c["hx"]}, ensure_ascii=False))
if any(r.get("why", "").startswith("error") for r in done): fail("a case raised an exception: " + next(r["why"] for r in done if r.get("why", "").startswith("error")))
if len(ok) < 0.6 * len(done): fail(f"only {len(ok)}/{len(done)} rewrites passed")
print("SMOKE" if SMOKE else "FULL", "REWRITE RESULT:", "FAILED " + str(FAILS) if FAILS else "OK", flush=True)
