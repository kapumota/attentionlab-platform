"""Compara la predicción L0 del planificador con lo que reporta el motor (L2).

Usar con un manifiesto completado por run_pilot. La memoria reportada por el
motor (L2) se conserva por separado de la medición NVML (L3).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import hashlib
import re
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from groups import compare_groups, llama_layout  # noqa: E402
from parse_logs import parse_llamacpp, parse_vllm  # noqa: E402

from app.core.capacity import GIB, KV_DTYPE_BYTES, kv_bytes_per_sequence, weight_bytes  # noqa: E402
from app.core.catalog import catalog_spec  # noqa: E402

MIB = 2**20


def _row(engine, model, quantity, predicted, reported, unit, threshold, note=""):
    resid = (predicted - reported) / reported if reported else math.nan
    status = "ok" if abs(resid) <= threshold else "explicar"
    return {
        "fecha": dt.date.today().isoformat(),
        "motor": engine,
        "modelo": model,
        "magnitud": quantity,
        "predicho_L0": round(predicted, 4),
        "reportado_L2": round(reported, 4),
        "unidad": unit,
        "residuo_rel": round(resid, 6),
        "estado": status,
        "nota": note,
    }


def compare_vllm(args) -> list[dict]:
    spec = catalog_spec(args.model)
    rep = parse_vllm(Path(args.log).read_text(encoding="utf-8", errors="replace"))
    rows = []
    if any(layer.kind != "full" for layer in spec.layers):
        raise SystemExit("L2 global no soportado para SWA/MLA; se requiere comparador por grupos/layout")
    if rep.weights_gib is not None:
        pred = float(weight_bytes(spec, args.weight_dtype)) / GIB
        rows.append(_row("vllm", args.model, "pesos", pred, rep.weights_gib, "GiB", args.threshold))
    if rep.available_kv_gib is not None and rep.kv_cache_tokens:
        per_token = KV_DTYPE_BYTES[args.kv_dtype] * sum(layer.cached_values_per_token for layer in spec.layers)
        per_block = per_token * args.block_size
        blocks = math.floor(rep.available_kv_gib * GIB / per_block)
        pred_tokens = blocks * args.block_size
        rows.append(_row("vllm", args.model, "tokens_kv_con_memoria_reportada", pred_tokens,
                         rep.kv_cache_tokens, "tokens", args.threshold,
                         "diagnóstico condicionado al presupuesto del log redondeado"))
    if rep.max_concurrency and rep.concurrency_context and rep.available_kv_gib is not None:
        if rep.concurrency_context != args.context:
            raise SystemExit("contexto en log distinto del manifiesto")
        per_seq = kv_bytes_per_sequence(spec, rep.concurrency_context, args.kv_dtype, args.block_size)
        pred = float(rep.available_kv_gib * GIB / per_seq)
        rows.append(_row("vllm", args.model, "concurrencia_max", pred, rep.max_concurrency, "x", args.threshold))
    return rows


def compare_llamacpp(args) -> list[dict]:
    spec = catalog_spec(args.model)
    reports = parse_llamacpp(Path(args.log).read_text(encoding="utf-8", errors="replace"))
    groups = llama_layout(reports, spec, args.kv_dtype, args.context)["groups"]
    rows = []
    for group in groups:
        kind = group["kind"]
        layer_specs = [l for l in spec.layers if l.kind == kind and l.window == group["window"]]
        if args.kv_dtype in {"q4_0", "q8_0"} and spec.head_dim % 32:
            raise ValueError("layout GGML fuera del modelo de grupos de 32 valores")
        values = sum(layer.cached_values_per_token for layer in layer_specs)
        predicted = float(group["cells"] * values * KV_DTYPE_BYTES[args.kv_dtype]) / MIB
        rows.append(_row("llama.cpp", args.model, "kv_bytes" if len(groups) == 1 else f"kv_{kind}_Mib",
                         predicted, group["reported_mib_L2"], "MiB", args.threshold,
                         f"{group['cells']} celdas reportadas; {len(layer_specs)} capas; {args.kv_dtype}"))
    return rows


def read_verified_layout(manifest: dict, directory: Path) -> dict | None:
    artifacts = manifest.get("artifacts", [])
    row = next((item for item in artifacts if item["name"] == "vllm-cache-layout.json"), None)
    if row is None:
        return None
    raw = (directory / row["name"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("hash de layout distinto del manifiesto")
    layout = json.loads(raw)
    if layout["version"] not in manifest["engine_version"]:
        raise ValueError("versión del layout distinta del motor registrado")
    return layout


def compare_report(args, manifest):
    if args.engine == "llamacpp":
        return compare_llamacpp(args)
    spec = catalog_spec(args.model)
    layout = read_verified_layout(manifest, Path(args.run_manifest).parent)
    if layout is None:
        return compare_vllm(args)
    groups = compare_groups(spec, layout, args.kv_dtype)
    rows = [
        _row("vllm", args.model, f"grupo_{i}_{group['kind']}_bytes_por_pagina_capa",
             group["predicted_page_bytes_per_layer_L0"], group["reported_page_bytes_per_layer_L2"],
             "B", args.threshold, f"{len(group['layers'])} capas; página de {group['block_size']} tokens")
        for i, group in enumerate(groups)
    ]
    if all(layer.kind == "full" for layer in spec.layers):
        rows.extend(compare_vllm(args))
    return rows


def short_engine_version(text: str) -> str:
    """Una sola línea para el CSV; el texto completo queda en el manifiesto con hash."""
    m = re.search(r"version:\s*(\d+)\s*\((\w+)\)", text)
    if m:
        return f"{m.group(1)} ({m.group(2)})"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engine", choices=["vllm", "llamacpp"])
    parser.add_argument("--model", required=True, help="id del catálogo")
    parser.add_argument("--log", required=True)
    parser.add_argument("--kv-dtype", default="bf16", choices=list(KV_DTYPE_BYTES))
    parser.add_argument("--weight-dtype", default="bf16")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--context", type=int, default=4096, help="-c usado en llama.cpp")
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--out", required=True)
    parser.add_argument("--engine-version", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--run-manifest", required=True, help="JSON con identidad de modelo, versión, revisión y hash del log")
    args = parser.parse_args()

    manifest = json.loads(Path(args.run_manifest).read_text())
    digest = hashlib.sha256(Path(args.log).read_bytes()).hexdigest()
    expected = {"engine":args.engine,"model":args.model,"engine_version":args.engine_version,"model_revision":args.model_revision,"log_sha256":digest,"kv_dtype":args.kv_dtype,"weight_dtype":args.weight_dtype,"block_size":args.block_size,"context":args.context}
    if any(manifest.get(k) != v for k,v in expected.items()):
        raise SystemExit("manifest incompatible con argumentos o log")
    if not 0 <= args.threshold <= 1 or args.block_size < 1 or args.context < 1:
        raise SystemExit("parámetros inválidos")
    if manifest.get("status") != "pilot_complete" or not manifest.get("stream", {}).get("complete_sse"):
        raise SystemExit("el manifiesto no acredita un piloto completado")
    if manifest.get("checkpoint", {}).get("status") not in {
        "snapshot_config_y_pesos_verificados", "gguf_hash_verificado_revision_declarada"
    }:
        raise SystemExit("falta procedencia del checkpoint")
    try:
        rows = compare_report(args, manifest)
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    if not rows:
        raise SystemExit("log sin magnitudes reconocidas; no se escribió resultado")
    for row in rows:
        row.update(engine_version=short_engine_version(args.engine_version), model_revision=args.model_revision, log_sha256=digest, manifest_sha256=hashlib.sha256(Path(args.run_manifest).read_bytes()).hexdigest())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists() or out.stat().st_size == 0
    if not new:
        with out.open(newline="", encoding="utf-8") as fh:
            if next(csv.reader(fh), []) != list(rows[0]):
                raise SystemExit("CSV con esquema incompatible; use otro archivo")
    with out.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
