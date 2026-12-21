# W4 runner: Arm B generation on Kaggle T4 x2 with llama-server. Run after the module-writing cells.
# SMOKE=True: 3 cases, full path (download, server, generation, checks, pair export), prints FAIL: lines.
import os, sys, json, glob, time, hashlib, subprocess, tarfile, threading, collections, shutil, random
from concurrent.futures import ThreadPoolExecutor, as_completed

SMOKE = os.environ.get("ARMB_SMOKE", "1") == "1"         # set by the first cell
N_LIMIT = 3 if SMOKE else int(os.environ.get("ARMB_N", "400"))
TEACHER_REPO = os.environ.get("ARMB_REPO", "unsloth/medgemma-27b-text-it-GGUF")
TEACHER_FILE = os.environ.get("ARMB_FILE", "medgemma-27b-text-it-Q4_K_M.gguf")
NP = int(os.environ.get("ARMB_NP", "4"))                 # parallel slots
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
chunk_files = find("chunk400.jsonl")
assert chunk_files, "Attach the W1 notebook output (chunk400.jsonl)."
cases = [json.loads(l) for l in open(chunk_files[0]) if l.strip()]
print("cases in chunk:", len(cases))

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

# ---- llama.cpp (prebuilt CUDA release, same as xiaohuang610/meddroid-v9-grounded-sft-t4)
import requests
TAG = "b13559"; BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}"
BIN = f"{TMP}/llama_bin"
if not glob.glob(f"{BIN}/**/llama-server", recursive=True):
    os.makedirs(BIN, exist_ok=True)
    for name in (f"llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"cudart-llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"):
        p = f"{BIN}/{name}"
        with requests.get(f"{BASE}/{name}", stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(p, "wb") as fo:
                for ch in r.iter_content(1 << 20): fo.write(ch)
        tarfile.open(p).extractall(BIN); os.remove(p)
SRV = glob.glob(f"{BIN}/**/llama-server", recursive=True)[0]; os.chmod(SRV, 0o755)

# ---- teacher GGUF
from huggingface_hub import hf_hub_download
t = time.time()
GGUF = hf_hub_download(TEACHER_REPO, TEACHER_FILE, local_dir=f"{TMP}/teacher")
h = hashlib.sha256()
with open(GGUF, "rb") as fo:
    for ch in iter(lambda: fo.read(1 << 24), b""): h.update(ch)
TEACHER = {"repo": TEACHER_REPO, "file": TEACHER_FILE, "bytes": os.path.getsize(GGUF), "sha256": h.hexdigest()}
print("teacher:", TEACHER, f"({time.time()-t:.0f}s)", flush=True)
json.dump(TEACHER, open(f"{W}/teacher_info.json", "w"), indent=1)

# ---- server
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = ":".join(sorted({os.path.dirname(p) for p in glob.glob(f"{BIN}/**/*.so*", recursive=True)}) | {"/usr/local/nvidia/lib64", "/usr/local/cuda/lib64"}) + ":" + env.get("LD_LIBRARY_PATH", "")
LOG = open(f"{W}/llama_server.log", "w")
srv = subprocess.Popen([SRV, "-m", GGUF, "-ngl", "99", "-ts", "1,1", "-c", str(CTX_SLOT * NP), "-np", str(NP),
                        "--host", "127.0.0.1", "--port", "8080", "--seed", "42"], stdout=LOG, stderr=subprocess.STDOUT, env=env)
S = requests.Session()
for _ in range(600):
    try:
        if S.get("http://127.0.0.1:8080/health", timeout=2).json().get("status") == "ok": break
    except Exception: pass
    if srv.poll() is not None: break
    time.sleep(2)
else:
    pass
if srv.poll() is not None:
    LOG.flush(); print(open(f"{W}/llama_server.log").read()[-3000:]); raise SystemExit("FAIL: llama-server did not start")
print("server up", round(time.time() - T0), "s;", subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv"], capture_output=True, text=True).stdout, flush=True)

TOK = collections.Counter()
def llm(messages, max_tokens, temperature):
    r = S.post("http://127.0.0.1:8080/completion", timeout=1800, json={
        "prompt": armb.gemma(messages), "n_predict": max_tokens, "temperature": temperature, "top_k": 40, "top_p": 0.95,
        "stop": ["<end_of_turn>", "<start_of_turn>"], "cache_prompt": True, "seed": 42})
    r.raise_for_status(); j = r.json(); tm = j.get("timings") or {}
    TOK["prompt"] += tm.get("prompt_n", 0); TOK["gen"] += tm.get("predicted_n", 0); TOK["gen_ms"] += tm.get("predicted_ms", 0)
    if j.get("truncated") or j.get("stop_type") == "limit":
        TOK["hit_limit"] += 1
    return j.get("content", "")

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
            fo.write(json.dumps({**r[k], "meta": {"scenario": r["scenario"], "source": "armB-medgemma27b"}}, ensure_ascii=False) + "\n")
why = collections.Counter((r.get("why") or "")[:60] for r in recs if r["status"] != "ok")
summ = {"records": len(recs), "ok": len(ok), "pass_rate": round(len(ok) / max(1, len(recs)), 3),
        "this_session_cases": n, "this_session_gen_s": round(gen_s), "sec_per_case_wall": round(gen_s / max(1, n), 1),
        "gen_tok_per_s_per_slot": round(TOK["gen"] / max(1, TOK["gen_ms"] / 1000), 2), "tokens": dict(TOK),
        "fixes_hist": dict(collections.Counter(r["fixes"] for r in recs)),
        "first_try_ok": sum(r["status"] == "ok" and r["fixes"] == 0 for r in recs),
        "by_scenario": {s: f"{sum(r['status']=='ok' for r in recs if r['scenario']==s)}/{sum(r['scenario']==s for r in recs)}" for s in ("none", "wrong", "right")},
        "drop_reasons": why.most_common(12), "teacher": TEACHER, "total_s": round(time.time() - T0)}
print("\nSUMMARY_JSON " + json.dumps(summ, ensure_ascii=False), flush=True)
# problems seen on first attempts (what the teacher gets wrong before fixes)
first = collections.Counter(p.split(":")[0][:70] for r in recs for x in r["log"] if x["attempt"] == 0 for p in x["problems"])
print("FIRST_ATTEMPT_PROBLEMS " + json.dumps(first.most_common(20)), flush=True)

# ---- smoke assertions
if n == 0 and todo: fail("no case was generated")
if any((r.get("why") or "").startswith("error") for r in recs): fail("a case raised an exception: " + next(r["why"] for r in recs if (r.get("why") or "").startswith("error")))
if TOK["hit_limit"]: print("WARN: some answers hit max_tokens:", TOK["hit_limit"])
for r in ok[:1]:
    print("\nEXAMPLE_OK_RECORD " + json.dumps(r, ensure_ascii=False)[:6000])
    for k in ("dx", "qt"):
        o, pr = checks.roundtrip(armb.official_case(next(c for c in cases if c["id"] == r["id"])), r["dx"]["response"], r["qt"]["response"])
        if pr: fail(f"saved pair does not validate: {pr}")
for r in [r for r in recs if r["status"] != "ok"][:2]:
    print("\nEXAMPLE_DROP " + json.dumps(r, ensure_ascii=False)[:3000])
print("\nSMOKE" if SMOKE else "\nFULL", "RUN RESULT:", "FAILED " + str(FAILS) if FAILS else "OK", flush=True)
