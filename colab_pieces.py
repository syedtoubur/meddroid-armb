"""Small saved pieces on a Colab T4, which can disappear after 15-20 minutes. Nothing here needs one long run:
  - every finished answer is written at once; all answers go to the bucket every 45 seconds;
  - each machine writes its own file, so a new machine can never overwrite the work of an old one;
  - a new machine reads what is in the bucket and does only what is missing;
  - a machine stops by itself after PIECE_MIN minutes, before Colab does it.
    python colab_pieces.py names|eval        env: PIECE_ROOT (bucket folder), PIECE_JOB, PIECE_MIN (default 12), PIECE_GGUF, PIECE_IN (folder with the inputs), CODE
names: the small model writes ROUND_TRIES name lists per learning patient (same prompt, sampling and seeds as run_round.py step 1)
eval : the first answer (diagnoses, red flags, verdict) for the 300 val cases, or for the two-sided test with EVAL_SET=wd (official code and sampling)"""
import collections, glob, json, os, random, socket, sys, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor

CODE = os.environ.get("CODE", os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, CODE)


def read(folder) -> dict:
    """All finished answers of all machines; a last line that was cut off when a machine died is ignored."""
    out = {}
    for f in sorted(glob.glob(f"{folder}/part_*.jsonl")):
        for x in open(f, encoding="utf-8"):
            try: r = json.loads(x)
            except ValueError: continue
            if "error" not in r: out.setdefault(r["id"], r)
    return out


def work(tasks, do, folder, push, minutes, threads=1, every=45):
    """tasks: [(id, data)]; do(data) -> dict. push(folder) copies the folder to the bucket. Returns (finished in all, open)."""
    os.makedirs(folder, exist_ok=True); t0 = time.time(); have = read(folder); todo = [t for t in tasks if t[0] not in have]
    print(f"{len(tasks)} tasks, {len(have)} done before, {len(todo)} open", flush=True)
    lock, stop, bad = threading.Lock(), threading.Event(), []
    fo = open(f"{folder}/part_{socket.gethostname()}_{uuid.uuid4().hex[:6]}.jsonl", "a", encoding="utf-8")

    def one(t):
        if stop.is_set() or time.time() - t0 > minutes * 60 or len(bad) > 5: return
        try: r = {"id": t[0], **do(t[1])}
        except Exception as e: r = {"id": t[0], "error": repr(e)[:200]}; bad.append(r)      # noqa: E702 - asked again by the next piece
        with lock: fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()

    def save():
        try: push(folder)
        except Exception as e: print("save failed, trying again:", repr(e)[:150], flush=True)  # noqa: BLE001

    def saver():
        while not stop.wait(every): save(); print(f"{(time.time() - t0) / 60:.1f} min: {len(read(folder))}/{len(tasks)}", flush=True)
    th = threading.Thread(target=saver, daemon=True); th.start()
    with ThreadPoolExecutor(threads) as ex: list(ex.map(one, todo))
    stop.set(); th.join(); fo.close()
    push(folder)                                                                     # the last save must work: an error here is shown
    n = len(set(read(folder)) & {t[0] for t in tasks}); print(f"PIECE RESULT: {'FAILED ' + str(bad[:3]) if len(bad) > 5 else 'OK'} | {n} of {len(tasks)} done, {len(tasks) - n} open, {len(bad)} errors", flush=True)
    return n, len(tasks) - n


def name_tasks(cases, tries):
    learn = cases["learn"]; random.Random(7).shuffle(learn)
    return [(f"{c['id']}#{k}", (c, k)) for c in learn for k in range(tries)]


def join_names(done, learn, tries) -> dict:
    """The file run_round.py expects: {patient: [name lists in the order of the seeds]}. Every list must be there."""
    miss = [f"{c['id']}#{k}" for c in learn for k in range(tries) if f"{c['id']}#{k}" not in done]
    assert not miss, f"{len(miss)} lists are missing, for example {miss[:3]}"
    return {c["id"]: [done[f"{c['id']}#{k}"]["names"] for k in range(tries)] for c in learn}


def main(kind):
    import meddroid_eval as M
    from huggingface_hub import sync_bucket
    IN, folder, dst = os.environ["PIECE_IN"], f"/content/{os.environ['PIECE_JOB']}", f"{os.environ['PIECE_ROOT']}/{os.environ['PIECE_JOB']}"
    os.makedirs(folder, exist_ok=True)
    try: sync_bucket(dst, folder)
    except Exception as e: print("nothing saved yet:", repr(e)[:120])  # noqa: BLE001
    push, mins, g = (lambda f: sync_bucket(f, dst)), float(os.environ.get("PIECE_MIN", "12")), os.environ["PIECE_GGUF"]
    if kind == "names":
        import llamabin, round_lib as L
        tries = int(os.environ.get("ROUND_TRIES", "4")); T = name_tasks(json.load(open(glob.glob(f"{IN}/round*_cases.json")[0])), tries)
        p, comp = llamabin.serve(g, 8, 4096, port=8099, log_path="/content/llama.log")   # Colab itself uses 8080
        def do(x):
            c, k = x
            raw = comp(f"<start_of_turn>user\n{L.prompt_of(c)}<end_of_turn>\n<start_of_turn>model\n", 1100, float(os.environ.get("ROUND_TEMP", "0.7")), seed=1000 + k, stop=["<end_of_turn>", "<start_of_turn>", '"redFlags"'])["content"]
            return {"names": L.names_of(raw), "raw": raw}
        work(T, do, folder, push, mins, 8); p.terminate()
    else:
        import pandas as pd
        from checks import DUMMY_QT
        from common import keep_row, make_case, normalise_dx
        rows = [r for r in pd.read_parquet(f"{IN}/val.parquet").to_dict("records") if keep_row(str(r["case_prompt"]), str(r["final_diagnosis"]))]; by = {str(r["pmcid"]): r for r in rows}
        if os.environ.get("EVAL_SET") == "wd":
            C = [{"id": f"{t['id']}#{s}", **make_case(by[t["id"]]["case_prompt"]), "wd": wd, "truth": by[t["id"]]["final_diagnosis"].strip()} for t in json.load(open(f"{CODE}/wd_testset.json")) for s, wd in (("wrong", t["wrong"]), ("right", normalise_dx(by[t["id"]]["final_diagnosis"])))]
        else:
            random.Random(42).shuffle(rows); C = [{"id": str(r["pmcid"]), **make_case(r["case_prompt"]), "truth": r["final_diagnosis"].strip()} for r in rows[:300]]
        real = M.V9(g, n_ctx=8192); v9 = lambda prompt, *a, **k: real(prompt, *a, **k) if "List the possible diagnoses" in prompt else DUMMY_QT  # noqa: E731
        def do(c):
            t0 = time.time(); out = M.run({k: v for k, v in c.items() if k in dict(M.CASE_KEYS)}, v9=v9)
            return {"truth": c["truth"], "wd": c.get("wd"), "out": out, "problems": M.validate(out, c), "seconds": round(time.time() - t0, 1)}
        work([(c["id"], c) for c in C], do, folder, push, mins)


if __name__ == "__main__":
    main(sys.argv[1])
