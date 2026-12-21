# W4 runner: Arm B generation on Kaggle T4 x2 with llama-server. Run after the module-writing cells.
# SMOKE=True: 3 cases, full path (download, server, generation, checks, pair export), prints FAIL: lines.
import os, sys, json, glob, time, hashlib, subprocess, tarfile, threading, collections, shutil, random
from concurrent.futures import ThreadPoolExecutor, as_completed

SMOKE = os.environ.get("ARMB_SMOKE", "1") == "1"         # set by the first cell
N_LIMIT = int(os.environ.get("ARMB_SMOKE_N", "6")) if SMOKE else int(os.environ.get("ARMB_N", "400"))
TEACHER_REPO = os.environ.get("ARMB_REPO", "unsloth/medgemma-27b-text-it-GGUF")
TEACHER_FILE = os.environ.get("ARMB_FILE", "medgemma-27b-text-it-Q4_K_M.gguf")   # exact name or a pattern like *UD-Q4_K_XL*.gguf
TAG = os.environ.get("ARMB_TAG", "mg27b")
NP = int(os.environ.get("ARMB_NP", "6"))                 # parallel slots
CTX_SLOT = 8192
TEMP = 0.3
BUDGET_H = float(os.environ.get("ARMB_BUDGET_H", "11.0"))  # stop starting new cases after this (12 h session limit)
W = "/kaggle/working"; TMP = "/kaggle/tmp"; os.makedirs(TMP, exist_ok=True)
T0 = time.time()
FAILS = []
def fail(msg):
    FAILS.append(msg); print("FAIL:", msg, flush=True)

def find(pattern):
    return sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))

# ---- inputs
import meddroid_eval as M, armb, checks
chunk_files = find(os.environ.get("ARMB_CHUNK", "chunk.jsonl"))
assert chunk_files, "Attach the prep notebook output (chunk.jsonl)."
cases = [json.loads(l) for l in open(chunk_files[0]) if l.strip()]
SHARD, NSHARD = int(os.environ.get("ARMB_SHARD", "0")), int(os.environ.get("ARMB_NSHARD", "1"))
per = -(-len(cases) // NSHARD)
cases = cases[SHARD * per:(SHARD + 1) * per]          # contiguous block for this notebook
print(f"cases in chunk: {len(chunk_files)} file(s); shard {SHARD}/{NSHARD}: {len(cases)} cases", flush=True)

# ---- resume: previous records (attached as input) + this session's file
REC = f"{W}/armB_records.jsonl"
done = {}
for f in find("armB_records.jsonl") + ([REC] if os.path.exists(REC) else []):
    for l in open(f):
        if l.strip():
            r = json.loads(l); done[r["id"]] = r
with open(REC, "w") as f:
    for r in done.values():
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
todo = [c for c in cases if c["id"] not in done][: max(0, N_LIMIT - len(done)) if not SMOKE else N_LIMIT]
print(f"already done {len(done)}, to do now {len(todo)}", flush=True)

# ---- llama.cpp (prebuilt CUDA release)
import requests, llamabin
llamabin.get()

# ---- teacher GGUF
from huggingface_hub import hf_hub_download, list_repo_files
import fnmatch
t = time.time()
files = list_repo_files(TEACHER_REPO)
ggufs = sorted(f for f in files if f.endswith(".gguf") and "mmproj" not in f.lower() and fnmatch.fnmatch(os.path.basename(f), TEACHER_FILE))
print("teacher repo GGUFs matching", TEACHER_FILE, ":", ggufs, flush=True)
assert ggufs, "no GGUF in the repo matches " + TEACHER_FILE + ": " + str([f for f in files if f.endswith('.gguf')])
parts = [f for f in ggufs if "-00001-of-" in f] or ggufs[:1]
if "-00001-of-" in parts[0]:                                   # split GGUF: download every part, load the first
    stem = parts[0].split("-00001-of-")[0]
    for f in ggufs:
        if f.startswith(stem):
            hf_hub_download(TEACHER_REPO, f, local_dir=f"{TMP}/teacher")
TEACHER_FILE = parts[0]
GGUF = hf_hub_download(TEACHER_REPO, TEACHER_FILE, local_dir=f"{TMP}/teacher")
h = hashlib.sha256()
with open(GGUF, "rb") as fo:
    for ch in iter(lambda: fo.read(1 << 24), b""): h.update(ch)
TEACHER = {"repo": TEACHER_REPO, "file": TEACHER_FILE, "bytes": os.path.getsize(GGUF), "sha256": h.hexdigest()}
print("teacher:", TEACHER, f"({time.time()-t:.0f}s)", flush=True)
json.dump(TEACHER, open(f"{W}/teacher_info.json", "w"), indent=1)

# ---- server (2 GPUs, layers split evenly)
srv, complete = llamabin.serve(GGUF, NP, CTX_SLOT, extra=("-ts", "1,1", "--jinja", "--reasoning-format", "deepseek"),
                              log_path=f"{W}/llama_server.log")
print("server up", round(time.time() - T0), "s;", subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv"], capture_output=True, text=True).stdout, flush=True)

TOK = collections.Counter()
import re as _re
def llm(messages, max_tokens, temperature):
    j = complete.chat(messages, max_tokens, temperature)
    tm = j.get("timings") or {}
    u = j.get("usage") or {}
    TOK["prompt"] += tm.get("prompt_n", u.get("prompt_tokens", 0)); TOK["gen"] += tm.get("predicted_n", u.get("completion_tokens", 0))
    TOK["gen_ms"] += tm.get("predicted_ms", 0)
    ch = (j.get("choices") or [{}])[0]
    if ch.get("finish_reason") == "length":
        TOK["hit_limit"] += 1
    msg = ch.get("message") or {}
    if msg.get("reasoning_content"):
        TOK["had_thinking"] += 1
    txt = msg.get("content") or ""
    return _re.sub(r"<think>.*?</think>|<\|channel\|>.*?<\|message\|>", "", txt, flags=_re.S)

# ---- generate
lock = threading.Lock()
def work(c):
    if time.time() - T0 > BUDGET_H * 3600:
        return None
    rec = armb.gen_case(c, llm, TEMP)
    with lock:
        with open(REC, "a") as fo:
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush(); os.fsync(fo.fileno())
    return rec

t_gen = time.time(); n = 0
with ThreadPoolExecutor(NP) as ex:
    for fut in as_completed([ex.submit(work, c) for c in todo]):
        r = fut.result()
        if r is None: continue
        n += 1
        print(f"[{n}/{len(todo)}] {r['id']} {r['scenario']:5s} {r['status']:4s} calls={r['calls']} fixes={r['fixes']} {r['seconds']}s "
              f"{(r.get('why') or '')[:160]}", flush=True)
gen_s = time.time() - t_gen
srv.terminate()

# ---- summary + training pairs
recs = [json.loads(l) for l in open(REC) if l.strip()]
ok = [r for r in recs if r["status"] == "ok"]
with open(f"{W}/train_pairs_armB.jsonl", "w") as fo:
    for r in ok:
        for k in ("dx", "qt"):
            fo.write(json.dumps({**r[k], "meta": {"scenario": r["scenario"], "source": f"armB-{TAG}", "provenance": r.get("provenance"), "layout": r.get("layout")}}, ensure_ascii=False) + "\n")
why = collections.Counter((r.get("why") or "")[:60] for r in recs if r["status"] != "ok")
summ = {"records": len(recs), "ok": len(ok), "pass_rate": round(len(ok) / max(1, len(recs)), 3),
        "this_session_cases": n, "this_session_gen_s": round(gen_s), "sec_per_case_wall": round(gen_s / max(1, n), 1),
        "gen_tok_per_s_per_slot": round(TOK["gen"] / max(1, TOK["gen_ms"] / 1000), 2), "tokens": dict(TOK),
        "fixes_hist": dict(collections.Counter(r["fixes"] for r in recs)),
        "first_try_ok": sum(r["status"] == "ok" and r["fixes"] == 0 for r in recs),
        "by_scenario": {s: f"{sum(r['status']=='ok' for r in recs if r['scenario']==s)}/{sum(r['scenario']==s for r in recs)}" for s in ("none", "wrong", "right")},
        "drop_reasons": why.most_common(12), "teacher": TEACHER, "tag": TAG, "total_s": round(time.time() - T0),
        "provenance_ok": dict(collections.Counter(r.get("provenance") for r in ok)),
        "truth_rank_ok": dict(collections.Counter(r.get("truth_rank") for r in ok)),
        "layout_ok": dict(collections.Counter(r.get("layout") for r in ok)),
        "unhinted_tried": sum(any(x["step"] == "dx_unhinted" for x in r["log"]) for r in recs),
        "checked_cases_per_gpu_hour": round(len(ok) / max(1e-9, gen_s / 3600), 1)}
print("\nSUMMARY_JSON " + json.dumps(summ, ensure_ascii=False), flush=True)
# problems seen on first attempts (what the teacher gets wrong before fixes)
first = collections.Counter(p.split(":")[0][:70] for r in recs for x in r["log"] if x["attempt"] == 0 for p in x["problems"])
print("FIRST_ATTEMPT_PROBLEMS " + json.dumps(first.most_common(20)), flush=True)

# ---- smoke assertions
if n == 0 and todo: fail("no case was generated")
if any((r.get("why") or "").startswith("error") for r in recs): fail("a case raised an exception: " + next(r["why"] for r in recs if (r.get("why") or "").startswith("error")))
if TOK["hit_limit"]: print("WARN: some answers hit max_tokens:", TOK["hit_limit"])
for r in ok[:3]:
    print("\nEXAMPLE_OK_RECORD " + json.dumps({k: r.get(k) for k in ("id", "scenario", "truth", "wd", "provenance", "truth_rank", "layout", "calls", "fixes")}, ensure_ascii=False))
    print("EXAMPLE_OK_DX " + r["dx"]["response"][:5000]); print("EXAMPLE_OK_QT " + r["qt"]["response"][:3000])
    for k in ("dx",):
        o, pr = checks.roundtrip(armb.official_case(next(c for c in cases if c["id"] == r["id"])), r["dx"]["response"], r["qt"]["response"])
        if pr: fail(f"saved pair does not validate: {pr}")
for r in [r for r in recs if r["status"] != "ok"][:2]:
    print("\nEXAMPLE_DROP " + json.dumps(r, ensure_ascii=False)[:3000])
print("\nSMOKE" if SMOKE else "\nFULL", "RUN RESULT:", "FAILED " + str(FAILS) if FAILS else "OK", flush=True)
