"""Arnés local de piloto. No admite comandos externos arbitrarios."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import nullcontext
from pathlib import Path

from .nvml_sampler import NvmlSampler


ROOT = Path(__file__).resolve().parents[2]
# Los procesos son locales, incluso si la máquina usa proxy para descargar modelos.
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def file_identity(path):
    with path.open("rb") as file:
        return {"name": path.name, "size_bytes": path.stat().st_size, "sha256": hashlib.file_digest(file, "sha256").hexdigest()}


def checkpoint(args):
    source = args.checkpoint.absolute()
    if not re.fullmatch(r"[a-f0-9]{40}", args.revision):
        raise ValueError("--revision debe ser un commit de 40 hexadecimales")
    if args.engine == "llamacpp":
        if source.suffix.lower() != ".gguf":
            raise ValueError("llama.cpp requiere un GGUF local")
        with source.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError("el checkpoint no tiene encabezado GGUF")
        if re.search(r"-\d+-of-\d+", source.stem):
            raise ValueError("GGUF multishard requiere un manifiesto de conversión separado")
        identity = file_identity(source)
        if identity["sha256"] != args.gguf_sha256:
            raise ValueError("GGUF difiere del SHA-256 declarado")
        return source, {"status": "gguf_hash_verificado_revision_declarada", "files": [identity]}
    rows = json.loads((ROOT / "models/manifest.json").read_text())
    match = next((r for r in rows if r["id"] == args.model and r.get("revision") == args.revision
                  and r["status"] == "VERIFIED_SHAPES"), None)
    if match is None:
        raise ValueError("vLLM requiere catálogo con shapes verificadas para esta revisión")
    if source.name != args.revision or source.parent.name != "snapshots":
        raise ValueError("vLLM requiere un directorio snapshots/<revision> de Hugging Face")
    config = file_identity(source / "config.json")
    if config["sha256"] != match["sha256"]:
        raise ValueError("config local difiere de revisión auditada")
    weights = []
    for shard in match["shards"]:
        name = shard["source"].rsplit("/",1)[-1]
        path = source / name
        with path.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 2 <= length <= 8 * 2**20 or hashlib.sha256(stream.read(length)).hexdigest() != shard["sha256"]:
                raise ValueError(f"cabecera distinta del checkpoint auditado: {name}")
        identity = file_identity(path)
        if identity["sha256"] != shard.get("hf_lfs_sha256"):
            raise ValueError(f"peso local difiere del SHA-256 remoto: {name}")
        weights.append(identity)
    if sorted(p.name for p in source.glob("*.safetensors")) != sorted(row["name"] for row in weights):
        raise ValueError("shards locales inesperados")
    auxiliary = [file_identity(p) for p in sorted(source.iterdir()) if p.is_file()
                 and p.name != "config.json" and p.suffix in {".json", ".model", ".txt", ".jinja"}]
    return source, {"status": "snapshot_config_y_pesos_verificados", "files": [config, *auxiliary, *weights]}


def command(args, source):
    exe = shutil.which("vllm" if args.engine == "vllm" else "llama-server")
    if not exe:
        raise ValueError("binario del motor ausente")
    host = ["--host", "127.0.0.1", "--port", str(args.port)]
    if args.engine == "vllm":
        if importlib.metadata.version("vllm") != "0.11.2":
            raise ValueError("este piloto usa vLLM 0.11.2")
        dtype = {"bf16": "bfloat16", "fp16": "float16"}[args.weight_dtype]
        if args.kv_dtype != args.weight_dtype:
            raise ValueError("el adaptador vLLM usa KV auto con dtype de pesos BF16/FP16")
        return [exe, "serve", str(source), *host, "--served-model-name", args.model, "--dtype", dtype,
                "--kv-cache-dtype", "auto", "--max-model-len", str(args.context), "--block-size", str(args.block_size),
                "--max-num-seqs", "1", "--max-num-batched-tokens", str(args.context),
                "--no-enable-prefix-caching", "--enforce-eager",
                "--worker-cls", "validation.engines.vllm_worker.AuditWorker"]
    kv = {"bf16": "bf16", "fp16": "f16", "q8_0": "q8_0", "q4_0": "q4_0"}[args.kv_dtype]
    return [exe, "--model", str(source), *host, "--alias", args.model, "--ctx-size", str(args.context),
            "--parallel", "1", "--cache-type-k", kv, "--cache-type-v", kv, "--n-gpu-layers", str(args.gpu_layers)]


def health(base, proc, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"salida del motor durante arranque ({proc.returncode})")
        try:
            with HTTP.open(base + "/health", timeout=2) as reply:
                if reply.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.25)
    raise TimeoutError("motor sin readiness")


def generate(base, args, phase, clock):
    payload = {"model": args.model, "prompt": args.prompt, "max_tokens": args.tokens,
               "temperature": 0, "stream": True}
    request = urllib.request.Request(base + "/v1/completions", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    first = None
    arrivals = []
    done = False
    phase("prefill_client")
    start = clock()
    with HTTP.open(request, timeout=args.timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            frame = json.loads(data)
            if any(choice.get("text") for choice in frame.get("choices", [])):
                now = clock()
                arrivals.append(now - start)
                if first is None:
                    first = now
                    phase("decode_client")
    if first is None or not done:
        raise ValueError("stream incompleto o sin texto")
    phase("idle_after_request")
    return {"ttft_client_s": first - start, "chunk_arrivals_s": arrivals, "complete_sse": done,
            "requested_max_tokens": args.tokens, "note": "fragmentos SSE; no equivalen a tokens"}


def run(args):
    output = args.output.absolute()
    output.mkdir(parents=True)
    begin = time.monotonic()
    clock = lambda: time.monotonic() - begin
    manifest = {"started_utc": dt.datetime.now(dt.UTC).isoformat(), "engine": args.engine, "model": args.model,
                "model_revision": args.revision, "kv_dtype": args.kv_dtype, "weight_dtype": args.weight_dtype,
                "block_size": args.block_size, "context": args.context, "hardware": platform.uname()._asdict(),
                "status": "failed", "scope": "pilot", "events": [], "prompt": args.prompt}
    log = output / "engine.log"
    stage = "checkpoint"
    proc = None
    sampler = None
    try:
        source, manifest["checkpoint"] = checkpoint(args)
        stage = "engine_version"
        cmd = command(args, source)
        output_version = subprocess.run([cmd[0], "--version"], capture_output=True, text=True, timeout=30, check=True)
        manifest["engine_version"] = (output_version.stdout + output_version.stderr).strip()
        if not manifest["engine_version"]:
            raise ValueError("versión del motor vacía")
        manifest["engine_binary"] = file_identity(Path(cmd[0]))
        manifest["command"] = cmd
        if args.engine == "vllm":
            manifest["packages"] = {name: importlib.metadata.version(name) for name in ("vllm","torch")}
        stage = "nvml"
        sampler = NvmlSampler(args.nvml_device, args.sample_ms, output / "nvml.csv", clock) if args.nvml_device is not None else None
        if sampler:
            manifest["nvml"] = {**sampler.device, "sample_interval_ms": args.sample_ms}
        env = dict(os.environ, ATTENTIONLAB_KV_LAYOUT=str(output / "vllm-cache-layout.json"))
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
        env["HF_HUB_OFFLINE"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = sampler.device["uuid"] if sampler else env.get("CUDA_VISIBLE_DEVICES", "0")

        def phase(name):
            manifest["events"].append({"phase": name, "elapsed_s": clock()})
            if sampler:
                sampler.phase = name

        base = f"http://127.0.0.1:{args.port}"
        with (sampler if sampler else nullcontext()), log.open("xb") as stream:
            if sampler:
                time.sleep(2 * sampler.interval)
            try:
                stage = "startup"
                phase("startup")
                proc = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                manifest["pid"] = proc.pid
                if sampler:
                    sampler.process_group = proc.pid
                health(base, proc, args.timeout)
                stage = "generation"
                manifest["stream"] = generate(base, args, phase, clock)
                if sampler:
                    time.sleep(2 * sampler.interval)
                manifest["status"] = "pilot_complete"
            finally:
                if proc:
                    phase("shutdown")
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                    manifest["shutdown_returncode"] = proc.returncode
        if sampler and sampler.error:
            stage = "nvml_capture"
            raise RuntimeError("falló muestreador NVML: " + sampler.error)
    except Exception as exc:
        manifest.update(status="failed", failure_stage=stage, failure_type=type(exc).__name__, failure_message=str(exc))
    finally:
        if log.exists():
            identity = file_identity(log)
            manifest["log_sha256"] = identity["sha256"]
        manifest["artifacts"] = [file_identity(p) for p in sorted(output.iterdir()) if p.is_file()]
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(manifest["status"], output)
    return manifest["status"] != "pilot_complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("vllm", "llamacpp"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--gguf-sha256")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--block-size", type=int, choices=(8,16,32,64), default=16)
    parser.add_argument("--weight-dtype", choices=("bf16","fp16","gguf"), default="bf16")
    parser.add_argument("--kv-dtype", choices=("bf16","fp16","q8_0","q4_0"), default="bf16")
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--nvml-device", type=int)
    parser.add_argument("--sample-ms", type=int, default=50)
    parser.add_argument("--port", type=int, default=8976)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--prompt", default="Explain in two short sentences why the sky is blue.")
    args = parser.parse_args()
    if not (16 <= args.context <= 16777216 and 1 <= args.tokens < args.context and 10 <= args.sample_ms <= 1000
            and 1024 <= args.port <= 65535 and 1 <= args.timeout <= 1800 and args.gpu_layers >= 0):
        parser.error("contexto, generación, puerto, timeout o muestreo fuera de rango")
    if args.engine == "llamacpp" and (args.weight_dtype != "gguf" or not args.gguf_sha256
                                       or args.nvml_device is not None and args.gpu_layers == 0):
        parser.error("llama.cpp requiere --weight-dtype gguf, SHA-256 y offload explícito para L3")
    if args.engine == "vllm" and args.weight_dtype == "gguf":
        parser.error("vLLM requiere BF16 o FP16")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
