"""GPU runner for the judge (Kaggle T4 x2, llama-server). Judge = Baichuan-M2-32B (Apache 2.0, Qwen2.5 family), chosen
instead of the planned MedGemma because MedGemma 2 wrote armB's training answers. Changed before any verdict was seen.

The disputed-case rule and decision rule are those of judge.py / compare.py. The question
defines each label with examples (Syed's change after the small test, where SPECIFIC and CATEGORY were mixed up; made
before any full-run result was seen). Added here:
  - control pairs with known answers: is the judge reliable enough to use?
  - strict reply check: a reply that is not exactly one of the four labels is asked again with a grammar and counted;
  - extra check, reported apart from the pre-registered result: cases that BOTH scorers marked wrong are judged too.
env: JUDGE_TAGS = models to judge (default the first three); JUDGE_SMOKE=1 -> controls + 5 disputed + 3 both-wrong cases per model; EVAL_ROOT = folder with eval_<tag>/shard*.jsonl
"""
import collections, glob, json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

import meddroid_eval as M
import compare
from judge import PROMPT, disputed
from metrics import strict_rank

SMOKE = os.environ.get("JUDGE_SMOKE", "1") == "1"
ROOT = os.environ.get("EVAL_ROOT", "/kaggle/working/evals")
W = os.environ.get("JUDGE_WORK", "/kaggle/working")
REPO = os.environ.get("JUDGE_REPO", "bartowski/baichuan-inc_Baichuan-M2-32B-GGUF")
FILE = os.environ.get("JUDGE_FILE", "baichuan-inc_Baichuan-M2-32B-Q4_K_M.gguf")
TAGS = tuple(os.environ.get("JUDGE_TAGS", "base,nbA,armB").split(","))
PAIRS = [(a, b) for i, b in enumerate(TAGS) for a in TAGS[:i]]
NP = 8
LABELS = ("SAME", "SPECIFIC", "CATEGORY", "NO")
GRAMMAR = 'root ::= "SAME" | "SPECIFIC" | "CATEGORY" | "NO"'
# (confirmed diagnosis, candidate, right label); none of these is an example in the prompt
CONTROLS = [
    ("Myocardial infarction", "Heart attack", "SAME"), ("Pulmonary embolism", "Pulmonary thromboembolism", "SAME"),
    ("Granulomatosis with polyangiitis", "Wegener's granulomatosis", "SAME"), ("Hansen's disease", "Leprosy", "SAME"),
    ("Hepatolenticular degeneration", "Wilson's disease", "SAME"), ("Takotsubo cardiomyopathy", "Stress-induced cardiomyopathy", "SAME"),
    ("Renal cell carcinoma", "Clear cell renal cell carcinoma", "SPECIFIC"), ("Meningitis", "Tuberculous meningitis", "SPECIFIC"),
    ("Vasculitis", "Giant cell arteritis", "SPECIFIC"), ("Lymphoma", "Follicular lymphoma", "SPECIFIC"),
    ("Thyroid cancer", "Papillary thyroid carcinoma", "SPECIFIC"), ("Intestinal obstruction", "Small bowel obstruction due to adhesions", "SPECIFIC"),
    ("Clear cell renal cell carcinoma", "Renal cell carcinoma", "CATEGORY"), ("Tuberculous meningitis", "Meningitis", "CATEGORY"),
    ("Giant cell arteritis", "Vasculitis", "CATEGORY"), ("Follicular lymphoma", "Lymphoma", "CATEGORY"),
    ("Papillary thyroid carcinoma", "Thyroid cancer", "CATEGORY"), ("Crohn's disease", "Inflammatory bowel disease", "CATEGORY"),
    ("Myocardial infarction", "Pulmonary embolism", "NO"), ("Sarcoidosis", "Tuberculosis", "NO"), ("Crohn's disease", "Ulcerative colitis", "NO"),
    ("Hypothyroidism", "Hyperthyroidism", "NO"), ("Bacterial meningitis", "Viral meningitis", "NO"),
    ("Hemolytic uremic syndrome", "Thrombotic thrombocytopenic purpura", "NO"), ("Acute appendicitis", "Acute cholecystitis", "NO"),
    ("Papillary thyroid carcinoma", "Medullary thyroid carcinoma", "NO"), ("Nocardiosis", "Infection", "NO"), ("Angiosarcoma", "Benign lesion", "NO"),
    ("Giant cutaneous squamous cell carcinoma", "Squamous cell carcinoma", "CATEGORY"), ("Recurrent pediatric pleomorphic adenoma", "Pleomorphic adenoma", "CATEGORY"),
    ("Drug-induced acute pancreatitis", "Acute pancreatitis", "CATEGORY"), ("Acute promyelocytic leukemia", "Acute myeloid leukemia", "CATEGORY"),
    ("Drug-induced acute pancreatitis", "Pancreatic cancer", "NO"), ("Osteosarcoma", "Osteoid osteoma", "NO")]
FAILS = []


def fail(m):
    FAILS.append(m); print("FAIL:", m, flush=True)


def build(truth, name):
    """Baichuan-M2 chat format (ChatML) with the thinking part already closed, so the reply starts with the label."""
    return ("<|im_start|>user\n" + PROMPT.format(truth=truth, name=name) +
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def parse(txt):
    t = re.sub(r"[^A-Z]", "", txt.upper())
    return t if t in LABELS else None


def ask(pair, complete):
    kw = {"stop": ["<|im_end|>", "<|im_start|>"]}
    p = build(*pair)
    raw = complete(p, 8, 0.0, **kw)["content"]
    lab = parse(raw)
    if lab:
        return {"label": lab, "raw": raw, "retry": False}
    lab = parse(complete(p, 8, 0.0, grammar=GRAMMAR, **kw)["content"])
    return {"label": lab, "raw": raw, "retry": True}


def names5(r):
    return [d["name"] for d in r["out"]["differential"]][:5]


def both_wrong(recs):
    return [r for r in recs if "out" in r and not r["id"].endswith("#wrongwd")
            and M.word_match_rank(r["truth"], names5(r)) <= 0 and strict_rank(r["truth"], names5(r)) <= 0]


def rank_of(r, V, ok=("SAME", "SPECIFIC", "CATEGORY")):
    """Same as judge.judge: the first name whose label is not NO gives the rank."""
    return next((i + 1 for i, n in enumerate(names5(r)) if V[(r["truth"], n)]["label"] in ok), 0)


def main():
    t0 = time.time()
    recs, sets = {}, {}
    for t in TAGS:
        recs[t] = [json.loads(l) for f in sorted(glob.glob(f"{ROOT}/eval_{t}/shard*.jsonl")) for l in open(f) if l.strip()]
        recs[t] = [r for r in recs[t] if not r["id"].endswith("#wrongwd")]
        d, b = disputed(recs[t]), both_wrong(recs[t])
        print(f"{t}: {len(recs[t])} cases, {len(d)} disputed, {len(b)} both-wrong", flush=True)
        if len(recs[t]) != 300 or len({r['id'] for r in recs[t]}) != 300:
            fail(f"{t}: expected 300 unique cases")
        sets[t] = (d[:5], b[:3]) if SMOKE else (d, b)
    if len({frozenset(r["id"] for r in v) for v in recs.values()}) != 1:
        fail("the models were not evaluated on the same cases")
    if FAILS:
        sys.exit("stopping before the GPU work")

    import llamabin
    from huggingface_hub import hf_hub_download
    gguf = hf_hub_download(REPO, FILE, local_dir=os.environ.get("JUDGE_TMP", "/kaggle/tmp/judge"))
    print("judge", REPO, FILE, os.path.getsize(gguf), f"bytes, {time.time()-t0:.0f}s", flush=True)
    srv, complete = llamabin.serve(gguf, NP, 1024, extra=("-ts", "1,1"), log_path=f"{W}/llama_server.log")
    print("server up", round(time.time() - t0), "s", subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout, flush=True)

    # controls first
    ctl = [(t, n, want, ask((t, n), complete)) for t, n, want in CONTROLS]
    hit = lambda x: x not in (None, "NO")  # noqa: E731
    good = sum(hit(v["label"]) == hit(want) for _, _, want, v in ctl)
    exact = sum(v["label"] == want for _, _, want, v in ctl)
    for t, n, want, v in ctl:
        print(f"CONTROL {'ok ' if v['label'] == want else 'BAD'} {t} | {n} -> {v['label']} (right: {want}) raw={v['raw']!r}")
    print(f"CONTROLS hit-or-miss {good}/{len(ctl)}, exact label {exact}/{len(ctl)}", flush=True)
    if good < 0.9 * len(ctl):
        fail(f"judge got only {good}/{len(ctl)} control pairs right (hit or miss)")
    if exact < 0.85 * len(ctl):
        fail(f"judge gave the exact label on only {exact}/{len(ctl)} control pairs")

    pairs = sorted({(r["truth"], n) for t in TAGS for s in sets[t] for r in s for n in names5(r)})
    print("unique pairs to judge:", len(pairs), flush=True)
    V, t1 = {}, time.time()
    with ThreadPoolExecutor(NP) as ex:
        for i, (p, v) in enumerate(zip(pairs, ex.map(lambda p: ask(p, complete), pairs)), 1):
            V[p] = v
            if i % 250 == 0:
                print(f"{i}/{len(pairs)} {time.time()-t1:.0f}s", flush=True)
    srv.terminate()
    sec = time.time() - t1
    print(f"judged {len(pairs)} pairs in {sec:.0f}s ({sec/max(1,len(pairs)):.2f}s each)")
    print("labels", collections.Counter(v["label"] for v in V.values()), "retries", sum(v["retry"] for v in V.values()))
    with open(f"{W}/verdicts.jsonl", "w") as f:
        for (t, n), v in V.items():
            f.write(json.dumps({"truth": t, "name": n, **v}, ensure_ascii=False) + "\n")
    if any(v["label"] is None for v in V.values()):
        fail("a pair has no valid label")
    if sum(v["retry"] for v in V.values()) > max(3, 0.05 * len(V)):
        fail("more than 5% of the replies were not a clean label")

    # results: main (pre-registered: disputed only) and extra (disputed + both-wrong)
    KINDS = {"main": (0, LABELS[:3]), "extra": (1, LABELS[:3]), "main_nocat": (0, LABELS[:2]), "extra_nocat": (1, LABELS[:2])}
    for kind, (ext, ok) in KINDS.items():               # *_nocat: a broader category is not counted as a hit
        out = f"{W}/result_{kind}"
        for t in TAGS:
            os.makedirs(f"{out}/eval_{t}", exist_ok=True)
            with open(f"{out}/eval_{t}/shard0.jsonl", "w") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs[t])
            use = sets[t][0] + (sets[t][1] if ext else [])
            jd = {r["id"]: rank_of(r, V, ok) for r in use}
            json.dump(jd, open(f"{out}/judged_{t}.json", "w"))
            rk = [jd.get(r["id"], strict_rank(r["truth"], names5(r)) if "out" in r else 0) for r in recs[t]]
            print(f"{kind.upper()}_RANKS " + json.dumps({"tag": t, "judged": len(jd), "judged_hits": sum(x > 0 for x in jd.values()),
                  "top1": round(sum(x == 1 for x in rk) / 3, 1), "top3": round(sum(0 < x <= 3 for x in rk) / 3, 1), "top5": round(sum(x > 0 for x in rk) / 3, 1)}))
        for a, b in PAIRS:
            print(f"{kind.upper()}_COMPARE " + json.dumps(compare.compare(out, a, b)))
    for t in TAGS:
        for kind, s in zip(("disputed", "bothwrong"), sets[t]):
            for r in s:
                k = rank_of(r, V)
                if k or kind == "disputed":
                    print("CASE " + json.dumps({"tag": t, "set": kind, "id": r["id"], "truth": r["truth"], "rank": k,
                          "strict": strict_rank(r["truth"], names5(r)), "loose": M.word_match_rank(r["truth"], names5(r)),
                          "names": [[n, V[(r["truth"], n)]["label"]] for n in names5(r)]}, ensure_ascii=False))
    print(f"total {(time.time()-t0)/60:.1f} min")
    print("SMOKE" if SMOKE else "FULL", "JUDGE RESULT:", "FAILED " + str(FAILS) if FAILS else "OK", flush=True)


if __name__ == "__main__":
    main()
