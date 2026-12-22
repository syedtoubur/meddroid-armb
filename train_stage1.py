# W6: Stage 1 training = Notebook A's Stage 1 recipe (tatsuyanakno/meddroid-final-train-and-eval-v2), unchanged except
# the dataset path. Continue from CryptoGod97/meddroid-v9-lora, loss on answers only, 2 epochs, lr 1e-4, batch 1 x 8,
# max length 4096, adamw_8bit, cosine, seed 42; then Q4_K_M GGUF export with size + SHA-256 check.
# Run in a Kaggle T4 notebook:  exec(open(f"{CODE}/train_stage1.py").read())  after setting the env vars below.
#   TRAIN_PAIRS = file name to train on (default train_pairs_armB.jsonl), TRAIN_SMOKE = "1" for the tiny test run.
import os, subprocess, sys, shutil, glob, json, random, re, time, hashlib

SMOKE = os.environ.get("TRAIN_SMOKE", "1") == "1"
PAIRS_NAME = os.environ.get("TRAIN_PAIRS", "train_pairs_armB.jsonl")
TAG = os.environ.get("TRAIN_TAG", "armB")
FAILS = []
def fail(m):
    FAILS.append(m); print("FAIL:", m, flush=True)

assert shutil.which("nvidia-smi") and "GPU" in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, "No GPU."
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "unsloth", "datasets>=2.19", "trl", "peft", "accelerate",
                "bitsandbytes", "pandas", "pyarrow", "requests", "huggingface_hub"], check=True)
from huggingface_hub import login
try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    HF_TOKEN = os.environ.get("HF_TOKEN", "")
if HF_TOKEN:
    login(HF_TOKEN)

# ---- 2. Load MedDroid-v9 (unchanged)
from unsloth import FastModel
import torch
MAX_SEQ = 4096
START = "CryptoGod97/meddroid-v9-lora"
model, tokenizer = FastModel.from_pretrained(model_name=START, max_seq_length=MAX_SEQ, load_in_4bit=True, full_finetuning=False)
for name, param in model.named_parameters():
    if "lora_" in name:
        param.requires_grad_(True)
model.print_trainable_parameters()

# ---- 3. Data (only the path changed; same 6-pair hold-out logic)
def find_all(pattern):
    return glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
PAIRS_FILES = sorted(find_all(PAIRS_NAME))
assert PAIRS_FILES, f"Attach the notebook output(s) that hold {PAIRS_NAME}."
def pair_key(r):                                         # a twin has the same patient id but another prompt (other working diagnosis)
    return hashlib.sha256(r["prompt"].encode()).hexdigest()
rows, seen = [], set()
for fp in PAIRS_FILES:                                   # one file per generation notebook (shards); de-duplicated
    for l in open(fp):
        if l.strip():
            r = json.loads(l)
            if pair_key(r) not in seen:
                seen.add(pair_key(r)); rows.append(r)
PAIRS = ";".join(PAIRS_FILES)
print(PAIRS, len(rows), "JSON pairs:", {k: sum(r["kind"] == k for r in rows) for k in ("dx", "qt")})
random.Random(0).shuffle(rows)
held = [r for r in rows if r["kind"] == "dx"][:4] + [r for r in rows if r["kind"] == "qt"][:2]
held_ids = {pair_key(r) for r in held}
json_train = [r for r in rows if pair_key(r) not in held_ids]
if SMOKE:
    json_train = json_train[:16]

tok = getattr(tokenizer, "tokenizer", tokenizer)
def to_text(p):
    msgs = [{"role": "user", "content": [{"type": "text", "text": p["prompt"]}]},
            {"role": "assistant", "content": [{"type": "text", "text": p["response"]}]}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False).removeprefix("<bos>")

from datasets import Dataset
def make_ds(pairs, max_len):
    texts, lens = [], []
    for p in pairs:
        t = to_text(p)
        n = len(tok(t, add_special_tokens=True)["input_ids"])
        if n <= max_len - 8:
            texts.append(t); lens.append(n)
    print(f"{len(texts)} examples, {sum(lens)/1e6:.2f}M tokens; median {sorted(lens)[len(lens)//2]}, max {max(lens)}; dropped (too long) {len(pairs)-len(texts)}")
    return Dataset.from_dict({"text": texts}).shuffle(seed=42)
ds1 = make_ds(json_train, MAX_SEQ)

# ---- 4. Training helper (unchanged)
from trl import SFTTrainer, SFTConfig
from transformers import TrainerCallback
class Budget(TrainerCallback):
    def __init__(self, seconds): self.t0, self.s = time.time(), seconds
    def on_step_end(self, args, state, control, **kw):
        if time.time() - self.t0 > self.s:
            control.should_training_stop = True
LOG = {}
def train_stage(name, ds, epochs, lr, budget_s):
    global trainer
    cfg = dict(dataset_text_field="text", max_seq_length=MAX_SEQ, per_device_train_batch_size=1, gradient_accumulation_steps=8,
               warmup_steps=12, num_train_epochs=epochs, learning_rate=lr, logging_steps=10, optim="adamw_8bit", weight_decay=0.01,
               lr_scheduler_type="cosine", seed=42, output_dir=f"/kaggle/tmp/outputs_{name}", report_to="none",
               save_strategy="steps", save_steps=100, save_total_limit=2)
    try:
        args = SFTConfig(**cfg)
    except TypeError:
        cfg["max_length"] = cfg.pop("max_seq_length"); args = SFTConfig(**cfg)
    try:
        trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=ds, args=args, callbacks=[Budget(budget_s)])
    except TypeError:
        trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=ds, args=args, callbacks=[Budget(budget_s)])
    try:
        from unsloth.chat_templates import train_on_responses_only
        trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\n", response_part="<start_of_turn>model\n")
        lab = trainer.train_dataset[0]["labels"]
        print("trained-on tokens in example 0:", sum(1 for x in lab if x != -100), "of", len(lab))
    except Exception as e:
        fail("train_on_responses_only unavailable (answer-only loss is required): " + repr(e)[:200])
    stats = trainer.train()
    hist = [(h["step"], round(h["loss"], 3)) for h in trainer.state.log_history if "loss" in h]
    print(f"[{name}] train_loss:", round(stats.training_loss, 4)); print(f"[{name}] loss by step:", hist)
    LOG[name] = {"examples": len(ds), "epochs": epochs, "lr": lr, "train_loss": stats.training_loss, "loss_by_step": hist,
                 "pairs_file": PAIRS, "smoke": SMOKE}
    json.dump(LOG, open("/kaggle/working/train_log.json", "w"))

# ---- 5. Stage 1 (unchanged settings; budget 3 h as in Notebook A)
t0 = time.time()
train_stage("stage1_json", ds1, epochs=2, lr=1e-4, budget_s=3 * 3600)
print("training minutes:", round((time.time() - t0) / 60, 1))
os.makedirs("/kaggle/tmp/lora", exist_ok=True)
model.save_pretrained("/kaggle/tmp/lora"); tokenizer.save_pretrained("/kaggle/tmp/lora")
shutil.copytree("/kaggle/tmp/lora", f"/kaggle/working/lora_{TAG}", dirs_exist_ok=True)

# ---- 7. Smoke test on held-out pairs (unchanged)
from meddroid_eval import pick_json, ICD10
FastModel.for_inference(model)
def generate(prompt, max_new=1600):
    msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new, do_sample=True, temperature=0.2, top_k=40, top_p=0.95)
    return tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
ok = 0
for r in (held[:2] if SMOKE else held):
    j = pick_json(generate(r["prompt"], 1600 if r["kind"] == "dx" else 1100))
    good = bool(j) and (len((j.get("differential") or [])) >= 3 if r["kind"] == "dx" else len(j.get("tests") or []) >= 4)
    print(r["kind"], "OK " if good else "BAD", str(j)[:300]); ok += good
print(f"{ok} held-out pairs gave valid JSON.")

# ---- 8. Export GGUF Q4_K_M (unchanged) + size and hash check
OUT = "/kaggle/tmp/gguf_out"
model.save_pretrained_gguf(OUT, tokenizer, quantization_method="q4_k_m")
ggufs = [g for root in (OUT, OUT + "_gguf", "/kaggle/tmp", os.getcwd()) for g in glob.glob(f"{root}/**/*.gguf", recursive=True)]
ggufs = sorted({g for g in ggufs if "mmproj" not in os.path.basename(g).lower()})
print([(g, round(os.path.getsize(g) / 1e9, 2)) for g in ggufs])
q4 = [g for g in ggufs if "q4_k_m" in g.lower()]
if not q4:
    fail("no Q4_K_M GGUF found")
else:
    dst = f"/kaggle/working/meddroid-v9-{TAG}.Q4_K_M.gguf"
    shutil.copy(q4[0], dst)
    size = os.path.getsize(dst) / 1e9
    h = hashlib.sha256(open(dst, "rb").read()).hexdigest()
    info = {"gguf": dst, "gb": round(size, 3), "sha256": h, "pairs_file": PAIRS, "train_examples": len(ds1), "smoke": SMOKE}
    json.dump(info, open(f"/kaggle/working/gguf_info_{TAG}.json", "w"), indent=1)
    print("GGUF_INFO " + json.dumps(info))
    # the chat template must be stored inside the GGUF (host rule; the export can drop it)
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gguf"], check=True)
        import gguf
        rd = gguf.GGUFReader(dst)
        f = rd.fields.get("tokenizer.chat_template")
        tmpl = bytes(f.parts[f.data[0]]).decode("utf-8", "replace") if f else ""
        info["chat_template_chars"] = len(tmpl)
        print("chat template in GGUF:", len(tmpl), "chars;", "start_of_turn" in tmpl)
        if "start_of_turn" not in tmpl:
            fail("the Gemma chat template is missing from the GGUF")
        json.dump(info, open(f"/kaggle/working/gguf_info_{TAG}.json", "w"), indent=1)
    except Exception as e:
        fail("could not read the GGUF metadata: " + repr(e)[:300])
    if not 2.0 < size < 3.2:
        fail(f"GGUF size {size:.2f} GB is outside 2.0-3.2 GB (about 2.5 GB expected)")
    # load test: the exported file must open in llama.cpp and answer (catches a broken export at the very end)
    try:
        sys.path.insert(0, os.environ.get("CODE", "/kaggle/working/code")); import llamabin
        del model; torch.cuda.empty_cache()
        proc, complete = llamabin.serve(dst, 1, 4096, log_path="/kaggle/working/llama_load_test.log")
        txt = complete('<start_of_turn>user\nReply with the JSON {"ok": true}<end_of_turn>\n<start_of_turn>model\n', 24, 0.0)["content"]
        proc.terminate()
        print("GGUF load test:", repr(txt))
        if not txt.strip():
            fail("GGUF answered with empty text")
    except Exception as e:
        fail("GGUF load test failed: " + repr(e)[:600])
print("\nSMOKE" if SMOKE else "\nFULL", "TRAIN RESULT:", "FAILED " + str(FAILS) if FAILS else "OK", flush=True)
