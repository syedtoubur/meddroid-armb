"""Free CPU rehearsal of the complete GPU script run_round.py: every file, count, gate, review and output is real, only the three models are fakes.
    ROUND_NO=2 CODE=<code folder> python test_run_round.py        (Kaggle CPU notebook with the same inputs as the GPU run)"""
import collections, glob, json, os, random, re, sys, zlib

CODE = os.environ["CODE"]; sys.path.insert(0, CODE)
import huggingface_hub, llamabin, round_lib as L, run_judge, test_harness, test_round

NO = os.environ.get("ROUND_NO", "1"); F = lambda p: sorted(glob.glob(f"/kaggle/input/**/{p}", recursive=True) + glob.glob(f"/kaggle/working/{p}"))
D = json.load(open(F(f"round{NO}_cases.json")[0])); C = D["learn"]; POOL = sorted({c["truth_norm"] for c in C}); test_harness.ALL.extend(POOL)
OWN = [(L.M.case_text(L.official_case(c)), L.M.case_text(L.official_case(L.bare(c))), c) for c in C]; KNOWN = {x[:2]: x[2] for x in run_judge.CONTROLS}; SAME = [re.escape(x) for x in re.split(r"\{truth\}|\{name\}", L.SAME_PROMPT.replace("{{", "{").replace("}}", "}"))]
calls, TEACHERS = collections.Counter(), {}


class Proc:
    def terminate(self): pass
    def wait(self): pass


def chat(messages, mt, temp, **kw):
    t = messages[0]["content"]; m = re.fullmatch("(.*)".join(SAME), t, re.S); seed = zlib.crc32(t.encode())
    if m:
        a, b = (m.group(1), m.group(2)) if L.SAME_PROMPT.index("{truth}") < L.SAME_PROMPT.index("{name}") else (m.group(2), m.group(1)); calls["name check"] += 1
        out = KNOWN.get((a, b)) or ("SAME" if L.key(a) == L.key(b) else "NO")
    elif "Do its facts give a real reason" in t:
        calls["support"] += 1; assert "Doctor's working diagnosis" not in t, "the support question must not show the doctor's opinion"
        c = next(c for _, b, c in OWN if b in t); out = "YES" if f'put "{c["truth_norm"]}"' in t and zlib.crc32(c["id"].encode()) % 5 else "NO"
    else:
        calls["teacher"] += 1; out = TEACHERS.setdefault(seed, test_round.teacher(seed))(messages, mt, temp)      # the same question again (a correction) goes to the same teacher
    return {"choices": [{"message": {"content": out}}]}


def comp(prompt, n=0, temp=0, stop=(), grammar=None, seed=0, **kw):
    if grammar: calls["reviewer"] += 1; return {"content": next(x for x in ("GOOD", "VALID", "NO") if f'"{x}"' in grammar)}
    if '"redFlags"' in stop:
        calls["names"] += 1; rng = random.Random(zlib.crc32(prompt.encode()) + seed); t = rng.sample(POOL, 5); w = re.search(r"Doctor's working diagnosis: (.+)", prompt)
        c = next(c for a, _, c in OWN if a in prompt); assert bool(w) == bool(c["wd"]), "the small model must see the working diagnosis"
        if rng.random() < .4: t[1] = c["truth_norm"]
        if w and rng.random() < .8: t[0] = w.group(1).strip()
        return {"content": '{"differential":[' + ",".join('{"name":%s,"icd10":"A"}' % json.dumps(x) for x in t) + "],"}
    return {"content": "It is in the case."}


comp.chat = chat
llamabin.serve = lambda *a, **k: (Proc(), comp)
FILE = "/tmp/fake-UD-Q4_K_XL.gguf"; open(FILE, "w").write("x"); huggingface_hub.hf_hub_download = lambda *a, **k: FILE; huggingface_hub.list_repo_files = lambda *a: ["fake-UD-Q4_K_XL.gguf"]
os.makedirs("/kaggle/tmp", exist_ok=True); os.environ.setdefault("ROUND_GGUF", "round*_cases.json")
src = open(f"{CODE}/run_round.py").read(); assert src.count('"9744ed7f"') == 1
g = {"__name__": "rehearsal"}; exec(compile(src.replace('"9744ed7f"', '""'), "run_round.py", "exec"), g)
rows = [json.loads(x) for x in open("/kaggle/working/round_train.jsonl")]; new = [r for r in rows if r.get("meta", {}).get("kind") == "round"]
by = collections.Counter(r["meta"]["scenario"] for r in new); print("fake calls", dict(calls)); print("new pairs", dict(by), "all pairs", len(rows))
bad = list(g["FAILS"]) + [r["id"] for r in new if (json.loads(r["response"])["anchoring"] is None) != (r["meta"]["scenario"] == "none")] + [r["id"] for r in new if ("Doctor's working diagnosis" in r["prompt"]) != (r["meta"]["scenario"] != "none")]
print("REHEARSAL RESULT:", "FAILED " + str(bad[:10]) if bad else "OK"); sys.exit(bool(bad))
