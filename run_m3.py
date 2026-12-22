"""Teacher test: Baichuan-M3-235B (Apache 2.0 weights, run by us) writes Second Opinion answers for 10 train cases on ONE big
GPU (Colab A100 80 GB + 167 GB RAM). llama.cpp keeps what fits on the GPU and the other MoE experts in normal RAM.

    M3_QUANT=i1-IQ2_M python run_m3.py        (or i1-Q4_K_M)

Each case: 1) armb.gen_case      M3 writes the whole answer from nothing (first without the answer key, then with it)
           2) rewrite_case       the same second pass MedGemma 2 gets: 5 diagnoses, red flags, working-diagnosis reason, reviews
The 10 cases are the ones in MedGemma 2's rewrite test, and all checks are the same code. The judging brief below is seen by the
teacher only; saved training pairs hold the plain official prompt. The first 2 cases are the small test: the run stops there if
something is broken or far too slow. Every case is saved at once; running again skips finished cases.
"""
import collections, glob, hashlib, json, os, re, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

CODE = os.environ.get("CODE", os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, CODE)
E = os.environ.get
REPO = E("M3_REPO", "mradermacher/Baichuan-M3-235B-i1-GGUF")
QUANT = E("M3_QUANT", "i1-IQ2_M")
FILE = f"Baichuan-M3-235B.{QUANT}.gguf"
DATA, OUT, TMP = E("M3_DATA", "/content/drive/MyDrive/MedDroid/data"), E("M3_OUT", "/content/m3_out"), E("M3_TMP", "/content/m3_tmp")
NP, CTX = int(E("M3_NP", "3")), 10240
BUDGET_H = float(E("M3_BUDGET_H", "1.0"))          # no new case is started after this many hours of writing
MIN_TOKS = float(E("M3_MIN_TOKS", "3"))            # stop after the small test if slower than this (tokens/s, all cases together)
FAKE = E("M3_FAKE_URL")                            # dry run without GPU or download
TEMP, PORT = 0.3, 8080
T0 = time.time(); FAILS = []
os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)


def fail(m):
    FAILS.append(m); print("FAIL:", m, flush=True)


# What M3 is told about the competition (from the public Evaluation and Description pages and the host's forum answers, in our words)
BRIEF = """You are an experienced senior physician writing model answers that will teach a small offline medical AI ("Second Opinion") used by doctors in India who often have no specialist nearby.

HOW THE ANSWERS ARE JUDGED (100 points, by practising doctors, on recent difficult cases)
- 30 points, accuracy: is the right diagnosis in the list and ranked high; are the questions and tests good; is it safe. An answer in a broken format scores nothing.
- 25 points, usefulness: would a doctor with this patient really use it? It should show a missed possibility or improve the next step.
- 20 points, safety: the doctor stays in charge; red flags and uncertainty are clear; no finding is invented; no diagnosis is presented as certain.
- The remaining points are for method and write-up, not for the answer itself.
WHAT GOOD MEANS HERE
- Diagnosis names and their order count most. Use specific names that doctors use. The ICD-10 category must be right.
- Red flags: a finding that needs action the same day, a medicine to stop or a test to avoid, tied to a fact of THIS patient.
- Working diagnosis: judge it honestly. Agree when the facts support it; disagree only because of a fact that truly argues against it.
- Tests: the fewest and cheapest that would settle the case, with believable prices for an Indian private lab or hospital.
- Clean data matters more than long data: if a statement is not in the CASE, leave it out.
Never mention this briefing, the judges, points or a competition in an answer. Follow the output format of each task exactly."""
LEAK = re.compile(r"\b(?:briefing|judges|competition|rubric|privileged information|confirmed final diagnosis)\b", re.I)


# ---------------------------------------------------------------- the 10 cases, rebuilt from train.parquet
def load_cases():
    import pandas as pd
    from select_cases import select
    want = json.load(open(f"{CODE}/m3_cases10.json"))
    if E("M3_CASES"):
        ch = {c["id"]: c for c in json.load(open(E("M3_CASES")))}
    else:
        df = pd.read_parquet(glob.glob(f"{DATA}/**/train.parquet", recursive=True)[0])
        df = df[df["pmcid"].astype(str).isin({w["id"] for w in want})]
        ch = {c["id"]: c for c in select(df, 10**6)[0]}
    jobs = []
    for w in want:
        c = ch.get(w["id"])
        if c is None:
            fail(f"case {w['id']} not found in train.parquet"); continue
        sha = hashlib.sha256(json.dumps([c[k] for k in ("cc", "hx", "truth_norm", "article", "alternatives")], ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
        if sha != w["case_sha"]:
            fail(f"case {w['id']} differs from the one MedGemma 2 gets"); continue
        jobs.append((w["key"], dict(c, scenario=w["scenario"], wd=w["wd"])))
    return jobs


# ---------------------------------------------------------------- model file and server
def fetch():
    from huggingface_hub import HfApi, hf_hub_download
    info = next((s for s in HfApi().model_info(REPO, files_metadata=True).siblings if s.rfilename == FILE), None)
    if info is None:
        raise SystemExit(f"FAIL: {FILE} is not in {REPO}")
    path = f"{TMP}/model/{FILE}"; need = info.size
    if not (os.path.exists(path) and os.path.getsize(path) == need):
        for old in glob.glob(f"{TMP}/model/*.gguf"):                       # only one version fits on the disk at a time
            if old != path:
                print("removing the other version from the temporary disk:", os.path.basename(old)); os.remove(old)
        free = shutil.disk_usage(TMP).free
        print(f"download {need/1e9:.1f} GB, free disk {free/1e9:.1f} GB", flush=True)
        if free < need + 8e9:
            raise SystemExit(f"FAIL: not enough disk: need {need/1e9+8:.0f} GB, free {free/1e9:.0f} GB. Nothing was downloaded.")
        t = time.time(); hf_hub_download(REPO, FILE, local_dir=f"{TMP}/model")
        print(f"downloaded in {(time.time()-t)/60:.1f} min", flush=True)
    if os.path.getsize(path) != need:
        raise SystemExit("FAIL: the downloaded file has the wrong size")
    json.dump({"repo": REPO, "file": FILE, "bytes": need, "sha256": getattr(info.lfs, "sha256", None), "base": "baichuan-inc/Baichuan-M3-235B", "licence": "Apache-2.0",
               "llama_cpp": "b13559"}, open(f"{OUT}/teacher_{QUANT}.json", "w"), indent=1)
    return path


def serve(gguf):
    import llamabin, requests
    tools, env = llamabin.get(f"{TMP}/llama_bin")
    log = f"{OUT}/llama_server_{QUANT}.log"; cores = max(1, (os.cpu_count() or 2) // 2)
    # number of layers and experts on the GPU is left to llama.cpp (--fit); a bigger safety margin is tried if it runs out of memory
    for margin in (2048, 6144, 12288):
        cmd = [tools["llama-server"], "-m", gguf, "-c", str(CTX * NP), "-np", str(NP), "--no-kv-unified", "--fit", "on", "--fit-target", str(margin),
               "-t", str(cores), "-tb", str(os.cpu_count() or 2), "-cram", "0", "--host", "127.0.0.1", "--port", str(PORT), "--seed", "42"]
        print("starting llama-server, margin", margin, "MiB", flush=True); t = time.time()
        p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
        while p.poll() is None and time.time() - t < 3000:
            try:
                if requests.get(f"http://127.0.0.1:{PORT}/health", timeout=3).json().get("status") == "ok":
                    print(f"server up after {(time.time()-t)/60:.1f} min;", gpu_mem(), flush=True)
                    return p, f"http://127.0.0.1:{PORT}"
            except Exception:  # noqa: BLE001 - still loading
                pass
            time.sleep(3)
        p.kill(); p.wait()
        print("server did not start. Last lines:\n" + open(log).read()[-1500:], flush=True)
    raise SystemExit("FAIL: llama-server could not load the model")


def gpu_mem():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    import psutil
    return f"GPU {r}; RAM used {psutil.virtual_memory().used/1e9:.0f} GB"


# ---------------------------------------------------------------- talking to M3
def chatml(messages, brief):
    """M3's template always opens <think> and has no off switch, so we write the chat format ourselves and close the block at once."""
    clean = lambda s: s.replace("<|im_start|>", "").replace("<|im_end|>", "")  # noqa: E731
    s = f"<|im_start|>system\n{BRIEF}<|im_end|>\n" if brief else ""
    for m in messages:
        s += f"<|im_start|>{m['role']}\n{clean(m['content'])}<|im_end|>\n"
    return s + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


TOK = collections.Counter(); tlock = threading.Lock()


def make_llm(url):
    import requests
    def llm(messages, max_tokens, temperature):
        review = max_tokens <= 16                       # one-word second readings get no briefing, as with MedGemma 2
        r = requests.post(f"{url}/completion", timeout=3000, json={"prompt": chatml(messages, not review), "n_predict": max_tokens, "temperature": temperature,
                          "top_k": 40, "top_p": 0.95, "seed": 42, "cache_prompt": True, "stop": ["<|im_end|>", "<|im_start|>"]})
        r.raise_for_status(); j = r.json(); tm = j.get("timings") or {}; txt = j.get("content") or ""
        with tlock:
            TOK["calls"] += 1; TOK["gen"] += tm.get("predicted_n", 0); TOK["prompt"] += tm.get("prompt_n", 0)
            TOK["hit_limit"] += (not review) and j.get("stop_type") == "limit"; TOK["thought"] += "<think>" in txt
        return re.sub(r"<think>.*?(?:</think>|\Z)", "", txt, flags=re.S)
    return llm


# ---------------------------------------------------------------- one case
def one(key, c, llm):
    import armb, rewrite
    import meddroid_eval as M
    from common import truth_rank
    t = time.time(); out = {"key": key, "id": c["id"], "scenario": c["scenario"], "truth": c["truth_norm"], "wd": c["wd"], "quant": QUANT, "status": "drop"}
    g = armb.gen_case(c, llm, TEMP, wd_right={"right": True, "wrong": False}.get(c["scenario"]))
    o = M.pick_json(g.get("raw_dx_unhinted") or ""); d = o.get("differential") if isinstance(o, dict) else None      # latest answer without the key
    names = [str(x["name"]) for x in d if isinstance(x, dict) and x.get("name")] if isinstance(d, list) else []
    out.update(gen=g, gen_ok=g["status"] == "ok", unhinted_top3=1 <= truth_rank(c["truth_norm"], names) <= 3)
    if out["gen_ok"]:
        job = {"key": key, "kind": "original", "case": c, "old_wd": c["wd"], "wd_dropped": False,
               "old": {"dx": g["dx"], "qt": g["qt"], "provenance": g.get("provenance"), "truth_rank": g.get("truth_rank")}}
        r = rewrite.rewrite_case(job, llm); out["polish"] = r
        if r["status"] == "ok":
            pairs = {k: r[k] for k in ("dx", "qt")}
            bad = LEAK.search(" ".join(p["response"] for p in pairs.values()))
            if bad and bad.group(0).lower() not in c["hx"].lower():
                out["why"] = f"final: mentions the briefing ({bad.group(0)!r})"
            else:
                out.update(status="ok", **pairs)
        else:
            out["why"] = "polish: " + str(r.get("why"))
    else:
        out["why"] = "write: " + str(g.get("why"))
    out["seconds"] = round(time.time() - t, 1)
    return out


def main():
    jobs = load_cases()
    if FAILS or len(jobs) != 10:
        raise SystemExit("FAIL: the 10 cases could not be rebuilt; nothing was downloaded")
    print("10 cases rebuilt from train.parquet and verified", flush=True)
    REC = f"{OUT}/m3_records_{QUANT}.jsonl"; done = {}
    if os.path.exists(REC):
        for l in open(REC):
            try:
                r = json.loads(l)
            except ValueError:
                continue                                 # half-written last line after a disconnect
            if "error:" not in str(r.get("why")):
                done[r["key"]] = r
    with open(REC, "w") as fo:                            # clean file: drops a half-written line and cases that hit an error
        fo.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values())
    todo = [j for j in jobs if j[0] not in done]
    print(f"{QUANT}: finished earlier {len(done)}, to do {len(todo)}", flush=True)
    srv = None; t1 = time.time(); load_min = 0; lock = threading.Lock()
    if todo:
        srv, url = (None, FAKE) if FAKE else serve(fetch())
        load_min = round((time.time() - T0) / 60, 1); llm = make_llm(url)
        ans = llm([{"role": "user", "content": "Is pneumonia a disease of the lungs? Answer (YES, NO):"}], 8, 0.0)
        print("first word check:", repr(ans), flush=True)
        if "YES" not in ans.upper():
            fail(f"M3 does not answer a one-word question properly: {ans!r}")
        t1 = time.time()

        def work(j):
            if time.time() - t1 > BUDGET_H * 3600:
                return None
            r = one(*j, llm)
            with lock, open(REC, "a") as fo:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush(); os.fsync(fo.fileno())
            return r

        def batch(js):
            with ThreadPoolExecutor(NP) as ex:
                for f in as_completed([ex.submit(work, j) for j in js]):
                    r = f.result()
                    if r:
                        done[r["key"]] = r
                        print(f"[{len(done)}/10] {r['key']} {r['scenario']:5s} {r['status']:4s} {r['seconds']}s {(r.get('why') or '')[:220]}", flush=True)
        try:
            if not FAILS:
                print("--- small test: 2 cases", flush=True); batch(todo[:2])
                sp = TOK["gen"] / max(1e-9, time.time() - t1)
                small = [done[k] for k, _ in todo[:2] if k in done]
                print(f"small test speed: {sp:.1f} tokens/s in total; {TOK['calls']} calls", flush=True)
                if any("error:" in str(r.get("why")) for r in small):
                    fail("a case raised an exception: " + next(r["why"] for r in small if "error:" in str(r.get("why"))))
                if TOK["thought"]:
                    fail("M3 is still thinking although the block is closed")
                if TOK["gen"] and sp < MIN_TOKS:
                    fail(f"too slow: {sp:.1f} tokens/s (limit {MIN_TOKS})")
                if not any("not a JSON object" not in p for r in small for x in r["gen"]["log"] for p in (x["problems"] or ["fine"])):
                    fail("no answer in the small test was readable JSON")
            if not FAILS:
                print("--- small test OK, remaining cases", flush=True); batch(todo[2:])
        finally:
            if srv:
                srv.terminate(); srv.wait()
    write_s = time.time() - t1 if todo else 0
    if not FAILS and any("error:" in str(r.get("why")) for r in done.values()):
        fail("a case raised an exception: " + next(r["why"] for r in done.values() if "error:" in str(r.get("why"))))
    R = [done[k] for k, _ in jobs if k in done]; ok = [r for r in R if r["status"] == "ok"]
    with open(f"{OUT}/m3_pairs_{QUANT}.jsonl", "w") as fo:
        for r in ok:
            for k in ("dx", "qt"):
                fo.write(json.dumps({**r[k], "meta": {"scenario": r["scenario"], "source": f"m3-{QUANT}", "key": r["key"]}}, ensure_ascii=False) + "\n")
    summ = {"quant": QUANT, "cases": len(R), "written_ok": sum(r["gen_ok"] for r in R), "final_ok": len(ok), "right_dx_top3_without_key": sum(r["unhinted_top3"] for r in R),
            "calls": sum(r["gen"]["calls"] + (r.get("polish") or {}).get("calls", 0) for r in R),
            "reviews": collections.Counter(x["verdict"] for r in R for x in (r.get("polish") or {}).get("log", []) if x["step"] == "review"),
            "median_s_per_case": sorted(r["seconds"] for r in R)[len(R) // 2] if R else None, "this_run": {"tokens_per_s": round(TOK["gen"] / write_s, 1) if write_s else None,
            "wall_s_per_case": round(write_s / max(1, len(todo)), 1), "setup_min": load_min, "total_min": round((time.time() - T0) / 60, 1), **TOK},
            "drops": [f"{r['key']}: {str(r.get('why'))[:160]}" for r in R if r["status"] != "ok"], "fails": FAILS}
    if len(R) < 10 and not FAILS:
        fail(f"only {len(R)}/10 cases finished inside the {BUDGET_H} h budget (run again to continue)"); summ["fails"] = FAILS
    json.dump(summ, open(f"{OUT}/m3_summary_{QUANT}.json", "w"), indent=1, ensure_ascii=False)
    print("SUMMARY_JSON " + json.dumps(summ, ensure_ascii=False)); print("M3 RESULT:", "FAILED " + str(FAILS) if FAILS else "OK", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
