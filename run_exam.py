# Exam of a round on Kaggle T4 x2: the model before and after training answers the same locked patients (official code and sampling); then Baichuan, which
# has never seen which model wrote what, checks the names.   env: EXAM_MODELS = "armD=<gguf name>,armE=<gguf name>", EXAM_NO (round whose locked patients are used),
# EXAM_WD=1: every new model also takes the two-sided working-diagnosis test (rule fixed on 24 Dec, before round 2)
import collections, glob, json, math, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor

CODE = os.environ["CODE"]; sys.path.insert(0, CODE); W = "/kaggle/working"
def find(p): return sorted(glob.glob(f"/kaggle/input/**/{p}", recursive=True))
from armb import official_case
from checks import same_disease
from common import use_split_layout
exam = json.load(open(find(f"round{os.environ.get('EXAM_NO', '1')}_cases.json")[0]))["exam"]; fresh = [c for c in json.load(open(find("check_cases.json")[0])) if c["id"].endswith("#fresh")]
CASES = [{"id": c["id"] + "#exam", **official_case(c), "truth": c["truth_norm"]} for c in exam] + fresh
CASES = [CASES[i] for i in sorted(range(len(CASES)), key=lambda i: (i * 37) % len(CASES))]            # mixed, so a small test holds both kinds
MODELS = dict(x.split("=") for x in os.environ["EXAM_MODELS"].split(","))

def patched(src):
    """eval_val.py on our own cases; only the diagnosis answer is generated."""
    A, B, C = 'json.dump(allc, open(f"{W}/eval_cases.json", "w"))', "time.sleep(30 if SMOKE else 120)", "for i, t in text.items(): print("
    assert src.count(A) == src.count(B) == src.count(C) == 1
    return src.replace(A, "allc = CHECK; cases, anchor = [], allc\n" + A).replace(B, "time.sleep(10)").replace(C, "for i, t in []: print(")

def mcnemar(a, b):
    n = a + b; return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n) if n else 1.0

def grade(out, label):
    """out: {model: [records]}, the first one is the old model; label(truth, name). Returns the table and, for every other model, the decision (rule fixed on 23 Dec, before any result)."""
    T, right = {}, {}
    for m, recs in out.items():
        c = collections.Counter(); right[m] = {}
        for r in recs:
            g = r["id"].split("#")[1]; N = [d["name"] for d in (r.get("out") or {}).get("differential", [])][:5]; c[g + " n"] += 1
            k = next((i + 1 for i, n in enumerate(N) if label(r["truth"], n) in ("SAME", "SPECIFIC")), 0); b = any(label(r["truth"], n) != "NO" for n in N)
            right[m][r["id"]] = k > 0
            c[g + " right first"] += k == 1; c[g + " right in five"] += k > 0; c[g + " right or broader"] += b
            c[g + " repeats"] += any(same_disease(N[i], N[j]) for i in range(len(N)) for j in range(i)); c[g + " exact repeats"] += len({x.lower() for x in N}) < len(N)
            c[g + " valid"] += "out" in r and not [p for p in r["problems"] if not p.startswith(("questions", "tests"))]
            c[g + " anchoring filled"] += bool((r.get("out") or {}).get("anchoring")); c[g + " no red flag"] += not (r.get("out") or {}).get("redFlags")
        T[m] = dict(sorted(c.items()))
    return {m: verdict(T, right, list(out)[0], m) for m in list(out)[1:]} | {"table": T}

def verdict(T, right, a, b):
    up = sum(right[b][i] and not v for i, v in right[a].items() if i.endswith("#exam")); down = sum(v and not right[b][i] for i, v in right[a].items() if i.endswith("#exam"))
    n = T[b]["exam n"] + T[b]["fresh n"]
    rule = {"exam: net gain of right diagnoses at least +5": up - down >= 5, "fresh: lists with a repeat not more than before": T[b]["fresh repeats"] <= T[a]["fresh repeats"],
            "fresh: right diagnoses at most 3 fewer than before": T[b]["fresh right in five"] >= T[a]["fresh right in five"] - 3, "valid format at least 98%": T[b]["exam valid"] + T[b]["fresh valid"] >= .98 * n}
    return {"newly right": up, "newly wrong": down, "p": round(mcnemar(up, down), 3), "rule": rule, "decision": "KEEP the new model" if all(rule.values()) else "GO BACK to the old model"}

def wd_verdict(recs):
    """100 val patients, each with a right and a wrong working diagnosis. armE had 75 / 42 / 45, armC 91 / 45."""
    a = lambda r: ((r.get("out") or {}).get("anchoring") or {}).get("supported")  # noqa: E731
    R, X = [r for r in recs if r["id"].endswith("#right")], [r for r in recs if r["id"].endswith("#wrong")]
    s = {"accepts right": sum(a(r) is True for r in R), "rejects wrong": sum(a(r) is False for r in X), "no verdict": sum(a(r) is None for r in recs)}
    rule = {"accepts right at least 85": s["accepts right"] >= 85, "rejects wrong at least 42": s["rejects wrong"] >= 42, "no verdict at most 10": s["no verdict"] <= 10}
    return {**s, "rule": rule, "decision": "PASS" if all(rule.values()) and len(R) == len(X) == 100 else "NOT PASSED"}

if __name__ == "__main__":
    src, out, FAILS = patched(open(f"{CODE}/eval_val.py").read()), {}, []
    for smoke in ("1", "0"):
        for m, gguf in MODELS.items():
            os.environ.update(EVAL_SET="wd", EVAL_SMOKE=smoke, EVAL_TAG=m + ("small" if smoke == "1" else ""), EVAL_GLOB=gguf)
            g = {"__name__": "eval", "CHECK": CASES[:4] if smoke == "1" else CASES}; exec(src, g); out[m] = g["recs"]
            if g["FAILS"] or sum("out" not in r for r in g["recs"]) > (0 if smoke == "1" else 3): FAILS.append(m + " " + str(g["FAILS"])); break
        if FAILS: break
    if os.environ.get("EXAM_WD") == "1" and not FAILS:
        for m, gguf in list(MODELS.items())[1:]:
            os.environ.update(EVAL_SET="wd", EVAL_SMOKE="0", EVAL_TAG=m + "_wd", EVAL_GLOB=gguf); g = {"__name__": "eval"}
            exec(open(f"{CODE}/eval_val.py").read(), g); print("WD_JSON " + json.dumps({m: wd_verdict(g["recs"])}), flush=True)
    if FAILS: print("EXAM RESULT: FAILED", FAILS)
    else:
        json.dump(out, open(f"{W}/exam_answers.json", "w"), ensure_ascii=False)
        import llamabin, run_judge
        from huggingface_hub import hf_hub_download
        srv, comp = llamabin.serve(hf_hub_download(run_judge.REPO, run_judge.FILE, local_dir="/kaggle/tmp/judge"), 8, 1024, extra=("-ts", ",".join("1" * max(1, len(glob.glob("/proc/driver/nvidia/gpus/*")) or 1))), log_path=f"{W}/llama_judge.log")
        P = sorted({(r["truth"], d["name"]) for v in out.values() for r in v for d in (r.get("out") or {}).get("differential", [])}); Q = [x[:2] for x in run_judge.CONTROLS] + P
        with ThreadPoolExecutor(8) as ex: V = dict(zip(Q, (x["label"] for x in ex.map(lambda q: run_judge.ask(q, comp), Q))))
        srv.terminate(); ok = sum(V[x[:2]] == x[2] for x in run_judge.CONTROLS); print(f"JUDGE CONTROLS {ok}/{len(run_judge.CONTROLS)}")
        res = grade(out, lambda a, b: V[(a, b)] or "NO"); print("EXAM_JSON " + json.dumps(res))
        for m, v in out.items():
            for r in v: print("EX " + json.dumps({"m": m, "id": r["id"], "truth": r["truth"], "names": [[d["name"], V[(r["truth"], d["name"])]] for d in (r.get("out") or {}).get("differential", [])], "rf": (r.get("out") or {}).get("redFlags")}, ensure_ascii=False))
        print("EXAM RESULT:", "OK" if ok >= 30 else "FAILED: the judge is not reliable enough")
