"""Native Windows / WSL2 runner. Only the Python standard library is required."""
import argparse
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import socket
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WIN = os.name == "nt"
BUILD = ROOT / ("build-3090-win" if WIN else "build-3090-linux")
MODES = ("0", "1", "mmq", "mmvf", "topk")
PROMPT = """Продолжи модуль на языке 1С. Реализуй проверку заполнения, обработку
ошибок и пакетную запись документов без запросов в цикле. Объясни каждое решение.
Функция ЗаписатьДокументы(ТаблицаДокументов) Экспорт
"""
TRACE = "ggml_cuda_rtx3090: dispatch "


def environment(mode):
    return dict(os.environ, GGML_CUDA_RTX3090=mode, GGML_CUDA_RTX3090_TRACE="1")


def binary(name):
    exe = name + (".exe" if WIN else "")
    for folder in ("Release", ""):
        path = BUILD / "bin" / folder / exe
        if path.is_file():
            return str(path)
    raise SystemExit(f"Missing {exe} in {BUILD}. Run build first.")


def preflight():
    tools = ["cmake", "nvcc"] + ([] if WIN else ["ninja"])
    missing = [name for name in tools if not shutil.which(name)]
    if missing:
        raise SystemExit("Missing build tools in PATH: " + ", ".join(missing) + ". See rtx3090/README.md")
    if not (ROOT / "CMakeLists.txt").is_file():
        raise SystemExit("Run from a full checkout of the rtx3090-sm86 branch.")


def build(jobs):
    generator = ["-G", "Visual Studio 17 2022", "-A", "x64"] if WIN else ["-G", "Ninja"]
    subprocess.run(["cmake", "-S", ROOT, "-B", BUILD, *generator,
                    "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON",
                    "-DCMAKE_CUDA_ARCHITECTURES=86", "-DGGML_CUDA_GRAPHS=ON",
                    "-DGGML_CUDA_FA=ON", "-DLLAMA_BUILD_SERVER=ON",
                    "-DLLAMA_BUILD_TOOLS=ON", "-DLLAMA_BUILD_TESTS=ON",
                    "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF"], check=True)
    subprocess.run(["cmake", "--build", BUILD, "--config", "Release", "--parallel",
                    str(jobs), "--target", "llama-server", "llama-bench", "test-backend-ops"], check=True)


def test():
    exe = binary("test-backend-ops")
    for mode in ("0", "1"):
        path = BUILD / f"test-{mode}.log"
        print(f"Mode {mode} -> {path}", flush=True)
        with path.open("wb") as log:
            result = subprocess.run([exe, "test", "-b", "CUDA0", "-o", "TOP_K,MUL_MAT,MUL_MAT_ID"],
                                    env=environment(mode), stdout=log, stderr=subprocess.STDOUT)
        text = path.read_text(encoding="utf-8", errors="replace")
        if result.returncode or "CUDA0" not in text:
            raise SystemExit(f"CUDA backend tests failed or CUDA0 unavailable. Inspect {path}")
        hits = set(re.findall(TRACE + r"([\w-]+)", text))
        expected = {"topk-radix", "topk-merge", "mmvf-f32", "mmvf-bf16", "mmq", "mmq-id"}
        if (mode == "0" and hits) or (mode == "1" and not expected <= hits):
            raise SystemExit(f"Dispatch coverage incomplete. Observed {sorted(hits)}. Inspect {path}")
        print(f"Passed, dispatches {sorted(hits)}")


def server_args(a):
    cmd = [binary("llama-server"), "-m", str(a.model.resolve()), "--alias", "qwen4-35b-a3b",
           "--host", "127.0.0.1", "--port", str(a.port), "--no-webui", "--no-mmproj",
           "-c", str(a.ctx), "-ngl", "all", "-np", "1", "-fa", "on", "-ctk", "q8_0",
           "-ctv", "q8_0", "-b", "1024", "-ub", "256", "--cache-ram", "2048",
           "-ot", "per_layer_token_embd=CPU", "--lazy-mode", "off", "--jinja",
           "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0", "-bs"]
    if a.draft:
        cmd += ["-md", str(a.draft.resolve()), "--spec-type", "ngram-simple,draft-dflash2",
                "--spec-draft-n-max", "5", "--spec-draft-n-ubatch", "16",
                "--spec-draft-sampling", "greedy", "--spec-ngram-simple-size-n", "10",
                "--spec-ngram-simple-size-m", "15"]
    return cmd


def request(port, path, payload=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600 if payload else 3)
    try:
        conn.request("POST" if payload else "GET", path, json.dumps(payload) if payload else None,
                     {"Content-Type": "application/json"})
        res = conn.getresponse()
        body = res.read()
        if res.status != 200:
            raise RuntimeError(f"{path}: HTTP {res.status} {body[:256]!r}")
        return json.loads(body)
    finally:
        conn.close()


def sample(a, mode, prompt):
    path = BUILD / f"server-{mode}-{time.time_ns()}.log"
    # Do not accidentally benchmark an existing instance.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", a.port))
    print(f"Mode {mode} -> {path}", file=sys.stderr, flush=True)
    records = []
    with path.open("wb") as log:
        proc = subprocess.Popen(server_args(a), env=environment(mode), stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 600
            while True:
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"Server startup failed. Inspect {path}")
                try:
                    if request(a.port, "/health").get("status") == "ok":
                        break
                except (OSError, http.client.HTTPException, RuntimeError):
                    pass
                time.sleep(1)
            for i in range(a.repeats + 1):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited. Inspect {path}")
                payload = dict(prompt=prompt, seed=1000+i, n_predict=a.tokens, cache_prompt=False,
                               temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
                               stream=False, ignore_eos=True)
                data = request(a.port, "/completion", payload)
                t = data["timings"]
                if t["predicted_n"] != a.tokens or data.get("truncated"):
                    raise RuntimeError("Truncated sample or unexpected output length")
                if i:  # the first request warms the server
                    records.append(dict(seed=payload["seed"], prompt_n=t["prompt_n"],
                                        predicted_n=t["predicted_n"], pp=t["prompt_per_second"],
                                        tg=t["predicted_per_second"]))
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    hits = sorted(set(re.findall(TRACE + r"([\w-]+)", path.read_text(encoding="utf-8", errors="replace"))))
    if (mode == "0" and hits) or (mode != "0" and not hits):
        raise RuntimeError(f"Unexpected dispatch coverage {hits}. Inspect {path}")
    return dict(mode=mode, dispatch=hits, samples=records, median_tg=statistics.median(r["tg"] for r in records))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["build", "test", "serve", "compare"])
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--model", type=Path)
    p.add_argument("--draft", type=Path)
    p.add_argument("--ctx", type=int, default=65536)
    p.add_argument("--mode", choices=MODES, default="1")
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--prompt", type=Path, help="UTF-8 file for local comparison")
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    if min(a.jobs, a.ctx, a.tokens, a.repeats, a.port) < 1 or a.port > 65535:
        p.error("Expected positive sizes and a valid port")
    if a.action == "build":
        preflight()
        return build(a.jobs)
    if a.action == "test":
        return test()
    if not a.model or not a.model.is_file() or (a.draft and not a.draft.is_file()):
        p.error("Pass an existing --model and optional --draft GGUF")
    if a.action == "serve":
        return subprocess.call(server_args(a), env=environment(a.mode))
    if a.mode == "0":
        p.error("compare automatically uses 0 as the baseline. Choose a candidate mode.")
    prompt = a.prompt.read_text(encoding="utf-8-sig") if a.prompt else PROMPT
    base = sample(a, "0", prompt)
    candidate = sample(a, a.mode, prompt)
    if [s["prompt_n"] for s in base["samples"]] != [s["prompt_n"] for s in candidate["samples"]]:
        raise RuntimeError("Prompt token counts differ")
    print(json.dumps(dict(context_limit=a.ctx, draft=bool(a.draft), temperature=1.0,
                          baseline=base, candidate=candidate,
                          ratio=candidate["median_tg"]/base["median_tg"]), indent=2))


if __name__ == "__main__":
    sys.exit(main())
