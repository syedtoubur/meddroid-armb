"""Download the prebuilt llama.cpp CUDA release (b13559, as in xiaohuang610/meddroid-v9-grounded-sft-t4) once per session."""
import glob, os, tarfile
import requests

TAG = "b13559"
BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}"


def get(bin_dir="/kaggle/tmp/llama_bin"):
    if not glob.glob(f"{bin_dir}/**/llama-server", recursive=True):
        os.makedirs(bin_dir, exist_ok=True)
        for name in (f"llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"cudart-llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"):
            p = f"{bin_dir}/{name}"
            with requests.get(f"{BASE}/{name}", stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(p, "wb") as fo:
                    for ch in r.iter_content(1 << 20):
                        fo.write(ch)
            tarfile.open(p).extractall(bin_dir)
            os.remove(p)
    tools = {n: glob.glob(f"{bin_dir}/**/{n}", recursive=True)[0] for n in ("llama-server", "llama-cli")}
    for t in tools.values():
        os.chmod(t, 0o755)
    env = dict(os.environ)
    libs = sorted({os.path.dirname(p) for p in glob.glob(f"{bin_dir}/**/*.so*", recursive=True)} | {"/usr/local/nvidia/lib64", "/usr/local/cuda/lib64"})
    env["LD_LIBRARY_PATH"] = ":".join(libs) + ":" + env.get("LD_LIBRARY_PATH", "")
    return tools, env


def serve(gguf, n_parallel=1, ctx_per_slot=8192, port=8080, extra=(), log_path="/kaggle/working/llama_server.log", wait_s=1200):
    """Start llama-server on all GPUs; returns (process, complete) where complete(prompt, n_predict, temperature) -> dict."""
    import subprocess, time
    tools, env = get()
    lf = open(log_path, "w")
    proc = subprocess.Popen([tools["llama-server"], "-m", gguf, "-ngl", "99", "-c", str(ctx_per_slot * n_parallel),
                             "-np", str(n_parallel), "--host", "127.0.0.1", "--port", str(port), "--seed", "42", *extra],
                            stdout=lf, stderr=subprocess.STDOUT, env=env)
    s = requests.Session()
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if proc.poll() is not None:
            lf.flush()
            raise RuntimeError("llama-server exited:\n" + open(log_path).read()[-3000:])
        try:
            if s.get(f"http://127.0.0.1:{port}/health", timeout=2).json().get("status") == "ok":
                break
        except Exception:
            pass
        time.sleep(2)
    else:
        proc.terminate()
        raise RuntimeError("llama-server not ready:\n" + open(log_path).read()[-3000:])

    def complete(prompt, n_predict=1100, temperature=0.2, **kw):
        r = s.post(f"http://127.0.0.1:{port}/completion", timeout=1800, json={
            "prompt": prompt, "n_predict": n_predict, "temperature": temperature, "top_k": 40, "top_p": 0.95,
            "stop": ["<end_of_turn>", "<start_of_turn>"], "cache_prompt": True, "seed": 42, **kw})
        r.raise_for_status()
        return r.json()
    def chat(messages, max_tokens=1100, temperature=0.2, **kw):
        """OpenAI-style chat with the chat template stored in the GGUF (works for Gemma 3 and Gemma 4 / MedGemma 2).
        Thinking is switched off; any thinking text the server separates out is dropped."""
        r = s.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=1800, json={
            "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "top_k": 40, "top_p": 0.95,
            "seed": 42, "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}, **kw})
        r.raise_for_status()
        return r.json()
    complete.chat = chat
    return proc, complete
