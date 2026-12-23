# Approach B: a second training stage as in Notebook A (case -> published reasoning -> diagnosis, 1 epoch, lr 5e-5), continued from one of our own adapters, plus our
# own pairs so the answer format is kept. train_stage1.py is used as it is; only the start adapter, epochs, learning rate and data file change.
# Runs on Kaggle, or on Colab when the inputs are placed in /kaggle/input.   env: TRAIN_PAIRS, TRAIN_TAG, START_LORA (folder name), STAGE_EPOCHS, STAGE_LR, STAGE_MAXLOSS
import glob, json, os, sys


def build(src, epochs, lr, maxloss):
    step = "    def on_step_end(self, args, state, control, **kw):\n"
    guard = ("    def on_log(self, args, state, control, logs=None, **kw):\n"
             f"        if logs and 'loss' in logs and state.global_step <= 10 and float(logs['loss']) > {float(maxloss)}:\n"
             "            raise RuntimeError(f\"FAIL: first loss {logs['loss']} is too high, the start adapter was not loaded\")\n")
    for a, b in (('START = "CryptoGod97/meddroid-v9-lora"', "START = ADAPTER"), ("epochs=2, lr=1e-4", f"epochs={int(epochs)}, lr={float(lr)}"), (step, guard + step)):
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    return src


if __name__ == "__main__":
    CODE = os.environ["CODE"]; sys.path.insert(0, CODE); os.makedirs("/kaggle/working", exist_ok=True); os.makedirs("/kaggle/tmp", exist_ok=True); os.chdir("/kaggle/working")
    ADAPTER = os.path.dirname(sorted(glob.glob(f"/kaggle/input/**/{os.environ['START_LORA']}/adapter_config.json", recursive=True))[0])
    cfg = json.load(open(f"{ADAPTER}/adapter_config.json")); print("start adapter", ADAPTER, "r", cfg["r"], "alpha", cfg["lora_alpha"]); assert cfg["r"] == 8
    exec(compile(build(open(f"{CODE}/train_stage1.py").read(), os.environ.get("STAGE_EPOCHS", "2"), os.environ.get("STAGE_LR", "1e-4"), os.environ.get("STAGE_MAXLOSS", "9")), "train_stage1 (changed start)", "exec"), globals())
