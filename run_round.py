# Round data on Kaggle T4 x2: armD writes names -> the teacher checks them and writes the evidence -> Baichuan reviews -> round_train.jsonl.
# The first GATE patients are the small test: when they are not good enough the run stops there and saves the GPU time.
#   env: ROUND_GGUF (model that writes the names), ROUND_TRIES (default 4), ROUND_TEMP (default 0.7), ROUND_NO (default 1; reads round<NO>_cases.json), ROUND_MIN (answers needed, default 90),
#        ROUND_NAMES=1: the name lists were written before (colab_pieces.py) and are read from names_raw.json
import collections, fnmatch, glob, hashlib, json, os, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

CODE = os.environ.get("CODE", "/kaggle/working/code"); sys.path.insert(0, CODE)
W, TMP, NP, GATE = "/kaggle/working", "/kaggle/tmp", 8, 16
TRIES, TEMP = int(os.environ.get("ROUND_TRIES", "4")), float(os.environ.get("ROUND_TEMP", "0.7"))
NO, MIN = os.environ.get("ROUND_NO", "1"), int(os.environ.get("ROUND_MIN", "90"))
T0 = time.time(); FAILS = []
def fail(m): FAILS.append(m); print("FAIL:", m, flush=True)
def find(p): return sorted(glob.glob(f"/kaggle/input/**/{p}", recursive=True))
def mins(): return round((time.time() - T0) / 60, 1)
def each(f, xs):
    with ThreadPoolExecutor(NP) as ex: return list(ex.map(f, xs))
import icdlook, llamabin, report, reviewer, rewrite, round_lib as L
from run_judge import CONTROLS
print("official ICD entries", len(icdlook.book().docs), flush=True)
learn = json.load(open(find(f"round{NO}_cases.json")[0]))["learn"]; random.Random(7).shuffle(learn)
pairs_old = [json.loads(x) for x in open(find("train_pairs_armC_final.jsonl")[0]) if x.strip()]

RESUME = os.environ.get("ROUND_RESUME") == "1"       # finish an earlier run: only answers lost in the writing step are written again
before = [json.loads(x) for x in open(find("round_records.jsonl")[0]) if x.strip()] if RESUME else []

# ---- 1 the small model writes names from the case text alone (one server per GPU; writing stops after the list)
if os.environ.get("ROUND_NAMES") == "1":
    tries = json.load(open(find("names_raw.json")[0])); assert set(tries) == {c["id"] for c in learn} and all(len(v) == TRIES for v in tries.values()), "the name lists do not belong to these patients"
    print("name lists read:", sum(len(v) for v in tries.values()), flush=True)
elif not RESUME:
    g = find(os.environ["ROUND_GGUF"])[0]; print("names by", g, flush=True)
    S = [llamabin.serve(g, NP, 4096, port=8080 + k, extra=("-ts", "1,0" if k == 0 else "0,1"), log_path=f"{W}/llama_small{k}.log") for k in (0, 1)]
    def write(x):
        n, (c, k) = x
        p = f"<start_of_turn>user\n{L.prompt_of(c)}<end_of_turn>\n<start_of_turn>model\n"
        return c["id"], S[n % 2][1](p, 1100, TEMP, seed=1000 + k, stop=["<end_of_turn>", "<start_of_turn>", '"redFlags"'])["content"]
    todo = list(enumerate((c, k) for c in learn for k in range(TRIES))); tries = collections.defaultdict(list)
    with ThreadPoolExecutor(2 * NP) as ex:
        for i, raw in ex.map(write, todo): tries[i].append(L.names_of(raw))
    for p, _ in S: p.terminate(); p.wait()
    json.dump(tries, open(f"{W}/names_raw.json", "w"), ensure_ascii=False)
    n5 = sum(len(t) == 5 for v in tries.values() for t in v); print(f"{len(todo)} lists written, {n5} with five names, {mins()} min", flush=True)
    if n5 < .8 * len(todo): fail("too few complete lists")

# ---- 2 the teacher
from huggingface_hub import hf_hub_download, list_repo_files
REPO = "unsloth/medgemma-2-26B-A4B-it-GGUF"
NAME = sorted(f for f in list_repo_files(REPO) if fnmatch.fnmatch(os.path.basename(f), "*UD-Q4_K_XL*.gguf") and "mmproj" not in f.lower())[0]
srv = None
def start(repo, file, folder, ctx, extra=()):
    global srv
    if srv: srv.terminate(); srv.wait()
    p = hf_hub_download(repo, file, local_dir=f"{TMP}/{folder}")
    if folder == "teacher" and not start.seen:
        h = hashlib.sha256()
        with open(p, "rb") as fo:
            for ch in iter(lambda: fo.read(1 << 24), b""): h.update(ch)
        start.seen = True
        if not h.hexdigest().startswith("9744ed7f"): fail("not the same teacher file as before")
    srv, cp = llamabin.serve(p, NP, ctx, extra=("-ts", "1,1", *extra), log_path=f"{W}/llama_{folder}.log"); print("now running", file, mins(), "min", flush=True); return cp
start.seen = False
comp = start(REPO, NAME, "teacher", 8192, ("--jinja", "--reasoning-format", "deepseek"))
def llm(messages, max_tokens, temperature):
    ch = (comp.chat(messages, max_tokens, temperature).get("choices") or [{}])[0]
    return re.sub(r"<think>.*?</think>|<\|channel\|>.*?<\|message\|>", "", (ch.get("message") or {}).get("content") or "", flags=re.S)

if not RESUME:
    # can the teacher do the two checks? questions with known answers
    got = each(lambda x: L.ask_label(llm, x[0], x[1]), CONTROLS); good = sum(a == x[2] for a, x in zip(got, CONTROLS))
    hit = sum((a in L.HIT) == (x[2] in L.HIT) for a, x in zip(got, CONTROLS)); print(f"NAME CONTROLS exact {good}/{len(CONTROLS)}, right or not right {hit}/{len(CONTROLS)}", [(*x, a) for a, x in zip(got, CONTROLS) if a != x[2]], flush=True)
    if hit < 31: fail("the name check is not reliable enough")
    sup = dict(zip([c["id"] for c in learn], each(lambda c: L.ask_support(llm, c, c["truth_norm"]), learn)))
    off = [next(x["truth_norm"] for x in learn[i + 1:] + learn if x["disease"] != c["disease"]) for i, c in enumerate(learn[:40])]
    no = sum(not x for x in each(lambda x: L.ask_support(llm, *x), list(zip(learn[:40], off)))); print(f"SUPPORT: own diagnosis supported {sum(sup.values())}/{len(sup)}; another patient's diagnosis refused {no}/40", flush=True)
    if no < 32: fail("the support check is not reliable enough")
    names = dict(zip([c["id"] for c in learn], each(lambda c: L.settle_names(c, tries[c["id"]], lambda a, b: L.ask_label(llm, a, b)), learn)))
    v = list(names.values()); cnt = lambda f: sum(bool(f(x)) for x in v)  # noqa: E731
    print("NAMES " + json.dumps({"patients": len(v), "right disease named by armD in some try": cnt(lambda x: x["how"] == "own"), "a clean right list in some try": cnt(lambda x: x.get("own_clean")), "confirmed name must be added": cnt(lambda x: x["how"] == "added"),
          "of these named too broadly": cnt(lambda x: x.get("broader_only")), "added but not supported by the case (left out)": sum(names[i]["how"] == "added" and not sup[i] for i in names),
          "tries with the right disease": sum(x.get("tries_with_right", 0) for x in v), "tries with five different": sum(x.get("tries_five_different", 0) for x in v), "tries": sum(x.get("tries", 0) for x in v), "full five names": cnt(lambda x: len(x["names"]) == 5)}), flush=True)
    # a right working diagnosis must be supported by the case itself: the model names it because it was told, and must not learn to agree without a reason
    work = [c for c in learn if len(names[c["id"]]["names"]) >= 4 and (sup[c["id"]] or (names[c["id"]]["how"] == "own" and c["scenario"] != "right"))]
    count = lambda x: dict(collections.Counter(c["scenario"] for c in x)); print("WORKING DIAGNOSIS patients", count(learn), "to write", count(work), "| given wrong one not really wrong", cnt(lambda x: x["how"].startswith("the working")), flush=True)  # noqa: E731
    print("to write", len(work), "at", mins(), "min", flush=True)
else:
    names = {r["id"]: r["names"] for r in before}; lost = {r["id"] for r in before if r["status"] != "ok" and r.get("why", "").startswith("fill:")}
    work = [c for c in learn if c["id"] in lost]; print("RESUME", len(before), "earlier records,", sum(r["status"] == "ok" for r in before), "kept, to write again", len(work), flush=True)
J, done, lock = {}, [], threading.Lock()
def make(c):
    j, r = L.make_answer(c, names[c["id"]], llm)
    with lock:
        J[c["id"]] = j; done.append(r); print(f"[{len(done)}/{len(work)}] {r['id']} {r['names']['how']} {r['status']} calls={r['calls']} {r['seconds']}s {r.get('why','')[:200]}", flush=True)
if not FAILS:
    each(make, work[:GATE]); s = report.summary(done); report.show(s, "GATE (small test)")
    if s["pass_pct"] < 60 or s["crashes"]: fail(f"small test: {s['pass_pct']}% kept, {s['crashes']} crashes")
    else: each(make, work[GATE:])

# ---- 3 independent review, one repair, second review (same as run_rewrite.py)
kept = lambda: [r for r in done if r["status"] == "ok"]  # noqa: E731
if kept() and not FAILS:
    B = lambda: reviewer.make(start(reviewer.REPO, reviewer.FILE, "reviewer", 3072))  # noqa: E731
    ask = B(); R1 = kept(); todo = [(r, i) for r, i in zip(R1, each(lambda r: reviewer.review_answer(J[r["id"]], r, ask), R1)) if i]
    print("REVIEW 1", len(R1), "answers,", len(todo), "refused", dict(collections.Counter(p for _, i in todo for p, _n, _w in i)), flush=True)
    for r, i in todo: r["review1"] = i
    if todo:
        comp = start(REPO, NAME, "teacher", 8192, ("--jinja", "--reasoning-format", "deepseek"))
        each(lambda x: rewrite.revise(J[x[0]["id"]], x[0], x[1], llm), todo)
        ask = B(); R2 = [r for r, _ in todo if r["status"] == "ok"]
        for r, i in zip(R2, each(lambda r: reviewer.review_answer(J[r["id"]], r, ask), R2)):
            if not i: continue
            fl = [k for p, k, _w in i if p == "flags" and k is not None]
            if len(fl) == len(i) and len(fl) < len(r["flag_detail"]): rewrite.drop_flags(J[r["id"]], r, fl)
            else: r.update(status="drop", why="reviewer, second time: " + i[0][2]); r.pop("dx", None)
if srv: srv.terminate()

# ---- 4 training file
again = {r["id"] for r in done}; done.extend(r for r in before if r["id"] not in again)
with open(f"{W}/round_records.jsonl", "w") as fo:
    for r in done: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
ok = kept(); new = [{**r["dx"], "meta": {"scenario": r["scenario"], "source": f"round{NO}-" + r["names"]["how"], "kind": "round", "layout": r["layout"]}} for r in ok]; old = L.replay(pairs_old, seed=41 + int(NO))
with open(f"{W}/round_train.jsonl", "w") as fo:
    for p in new + old: fo.write(json.dumps(p, ensure_ascii=False) + "\n")
if done: report.show(report.summary(done), "FINAL REPORT")
print("ROUND_JSON " + json.dumps({"patients": len(learn), "answers kept": len(ok), "by kind": dict(collections.Counter(r["names"]["how"] for r in ok)), "by working diagnosis": dict(collections.Counter(r["scenario"] for r in ok)), "names the teacher had to replace": sum(L.left_names(r) for r in ok), "names in all": 5 * len(ok),
      "old pairs replayed": len(old), "training pairs": len(new) + len(old), "sha256": hashlib.sha256(open(f"{W}/round_train.jsonl", "rb").read()).hexdigest(), "minutes": mins()}), flush=True)
for r in done[::6]: print("RW " + json.dumps({k: r.get(k) for k in ("id", "truth", "status", "why", "names", "new", "review1")}, ensure_ascii=False))
if len(ok) < MIN: fail(f"only {len(ok)} new answers, at least {MIN} are needed")
for sc in {c["scenario"] for c in learn}:
    if sum(r["scenario"] == sc for r in ok) < MIN / 6: fail(f"too few answers with working diagnosis: {sc}")
print("ROUND DATA RESULT:", "FAILED " + str(FAILS) if FAILS else "OK", flush=True)
