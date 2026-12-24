"""Free CPU test: machines are killed in the middle of the work; the next one must finish exactly the rest.   python test_pieces.py"""
import json, os, shutil, signal, subprocess, sys, tempfile, time
import colab_pieces as P

if len(sys.argv) > 1:                                  # one "machine": its disk is empty, only the bucket survives
    bucket, disk = sys.argv[1:3]; shutil.copytree(bucket, disk, dirs_exist_ok=True); T = [(f"p{i}#{k}", (i, k)) for i in range(40) for k in range(4)]
    def push(f):
        for x in os.listdir(f): shutil.copy(f"{f}/{x}", f"{bucket}/{x}.tmp"); os.replace(f"{bucket}/{x}.tmp", f"{bucket}/{x}")
    def do(x):
        time.sleep(.1)
        if x == (3, 1) and not os.path.exists(bucket + ".err"): open(bucket + ".err", "w").close(); raise RuntimeError("one bad answer")
        return {"names": [f"n{x[0]}{x[1]}"] * 5}
    P.work(T, do, disk, push, float(sys.argv[3]), 4, every=.3); sys.exit()

D = tempfile.mkdtemp(); B = f"{D}/bucket"; os.makedirs(B); counts, bad = [], []
for n, kill in enumerate((1.5, 1.2, None, None)):
    p = subprocess.Popen([sys.executable, __file__, B, f"{D}/disk{n}", ".03" if n == 2 else "9"], stdout=subprocess.PIPE, text=True)
    if kill: time.sleep(kill); p.send_signal(signal.SIGKILL)
    out = p.communicate()[0]; counts.append(len(P.read(B)))
    if n == 0: open(f"{B}/part_zz.jsonl", "w").write('{"id": "p9#9", "na')       # a line cut off by the crash
    if not kill: print(out.strip().splitlines()[-1])
print("saved after each machine", counts)
learn = [{"id": f"p{i}"} for i in range(40)]; J = P.join_names(P.read(B), learn, 4)
if counts != sorted(counts) or not 0 < counts[0] < counts[2] < 160 or counts[-1] != 160: bad.append("work was lost or not finished")
if any(J[f"p{i}"][k][0] != f"n{i}{k}" for i in range(40) for k in range(4)): bad.append("lists in the wrong place")
lines = sum(1 for f in os.listdir(B) for _ in open(f"{B}/{f}")); print("answers written in all", lines, "for 160 tasks")
try: P.join_names({}, learn, 4); bad.append("missing lists were accepted")
except AssertionError: pass
print("RESULT", "FAILED " + str(bad) if bad else "OK"); sys.exit(bool(bad))
