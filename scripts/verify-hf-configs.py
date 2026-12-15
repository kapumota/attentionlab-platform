#!/usr/bin/env python3
"""Audita configs y encabezados de archivos SafeTensors por revisión, sin cargar código ni pesos."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import struct
import sys
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.core.catalog import CATALOG
from app.core.model_spec import spec_from_hf_config


HF = "https://huggingface.co"
OUT = Path("models")
MAX_HEADER = 8 * 2**20
GIT_SHA = re.compile(r"[0-9a-f]{40}")
SHARD = re.compile(r"model(?:-\d+-of-\d+)?\.safetensors")
DTYPE_WIDTH = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def get(url: str, limit: int, byte_range: tuple[int, int] | None = None) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "attentionlab-config-audit/3"})
    token = os.getenv("HF_TOKEN")
    if token:
        # urllib no reenvía cabeceras no redireccionables a la CDN.
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    if byte_range:
        request.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1]}")
    with urllib.request.urlopen(request, timeout=20) as response:
        if byte_range:
            expected = f"bytes {byte_range[0]}-{byte_range[1]}/"
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith(expected):
                raise ValueError("respuesta sin rango exacto")
        raw = response.read(limit + 1)
    if len(raw) > limit or (byte_range and len(raw) != limit):
        raise ValueError("longitud inesperada")
    return raw


def safetensors_header(url: str) -> bytes:
    prefix = get(url, 8, (0, 7))
    size, = struct.unpack("<Q", prefix)
    if not 2 <= size <= MAX_HEADER:
        raise ValueError("tamaño de cabecera fuera de rango")
    # El parámetro diferencia las dos URL para caches HTTP de rangos.
    return get(url + "?download=true", size, (8, 7 + size))


def expected_shapes(cfg: dict, spec) -> dict[str, tuple[int, ...]]:
    """Construye nombres y dimensiones por tensor, independientemente del contador agregado."""
    c = cfg.get("text_config", cfg)
    h, nq, nk, d = spec.hidden_size, spec.num_attention_heads, spec.num_kv_heads, spec.head_dim
    t = spec.model_type
    emb = (spec.vocab_size, h)
    expected = {"model.embed_tokens.weight": emb, "model.norm.weight": (h,)}
    if spec.params.lm_head:
        expected["lm_head.weight"] = emb

    def matrix(prefix, out, inp):
        expected[prefix + ".weight"] = (out, inp)

    def mlp(prefix, inter):
        matrix(prefix + ".gate_proj", inter, h)
        matrix(prefix + ".up_proj", inter, h)
        matrix(prefix + ".down_proj", h, inter)

    for i in range(spec.num_layers):
        p = f"model.layers.{i}."
        a = p + "self_attn."
        for name in ("input_layernorm", "post_attention_layernorm"):
            expected[p + name + ".weight"] = (h,)
        if t.startswith("gemma"):
            for name in ("pre_feedforward_layernorm", "post_feedforward_layernorm"):
                expected[p + name + ".weight"] = (h,)
        if spec.is_mla:
            r, rope, nope, v = (c[key] for key in ("kv_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim"))
            qr = c.get("q_lora_rank")
            if qr:
                matrix(a + "q_a_proj", qr, h)
                expected[a + "q_a_layernorm.weight"] = (qr,)
                matrix(a + "q_b_proj", nq * (nope + rope), qr)
            else:
                matrix(a + "q_proj", nq * (nope + rope), h)
            matrix(a + "kv_a_proj_with_mqa", r + rope, h)
            expected[a + "kv_a_layernorm.weight"] = (r,)
            matrix(a + "kv_b_proj", nq * (nope + v), r)
            matrix(a + "o_proj", h, nq * v)
        else:
            for key, width in (("q_proj", nq*d), ("k_proj", nk*d), ("v_proj", nk*d)):
                matrix(a + key, width, h)
                if t == "qwen2":
                    expected[a + key + ".bias"] = (width,)
            matrix(a + "o_proj", h, nq*d)
            if t in ("qwen3", "gemma3", "gemma3_text"):
                for key in ("q_norm", "k_norm"):
                    expected[a + key + ".weight"] = (d,)
        m = p + "mlp."
        if not spec.is_mla or i < c.get("first_k_dense_replace", 0) or i % c.get("moe_layer_freq", 1):
            mlp(m[:-1], c["intermediate_size"])
            continue
        for j in range(c["n_routed_experts"]):
            mlp(m + f"experts.{j}", c["moe_intermediate_size"])
        if c.get("n_shared_experts"):
            mlp(m + "shared_experts", c["moe_intermediate_size"] * c["n_shared_experts"])
        matrix(m + "gate", c["n_routed_experts"], h)
        if c.get("topk_method") == "noaux_tc":
            expected[m + "gate.e_score_correction_bias"] = (c["n_routed_experts"],)
    return expected


def read_shapes(header: bytes) -> tuple[dict, int]:
    entries = json.loads(header)
    tensors = {}
    used_bytes = 0
    for key, data in entries.items():
        if key == "__metadata__":
            continue
        shape, dtype = data["shape"], data["dtype"]
        start, end = data["data_offsets"]
        if any(type(x) is not int or x < 0 for x in shape) or end - start != math.prod(shape) * DTYPE_WIDTH[dtype]:
            raise ValueError("tensor o dtype no modelado")
        tensors[key] = (tuple(shape), dtype)
        used_bytes += end - start
    cursor = 0
    offsets = sorted(data["data_offsets"] for name, data in entries.items() if name != "__metadata__")
    for start, end in offsets:
        if cursor != start:
            raise ValueError("rangos de tensor desordenados o solapados")
        cursor = end
    return tensors, used_bytes


def compare_shapes(cfg: dict, spec, tensors: dict) -> dict:
    expected = expected_shapes(cfg, spec)
    if spec.model_type == "gemma3" and "text_config" in cfg:
        # Solo torre de lenguaje. Requiere prefijo único y verificable.
        roots = ("model.language_model.", "language_model.model.")
        matches = [root for root in roots if root + "embed_tokens.weight" in tensors]
        if len(matches) != 1:
            raise ValueError("layout multimodal desconocido")
        root = matches[0]
        tensors = {"model." + key[len(root):]: val for key, val in tensors.items() if key.startswith(root)}
    missing = set(expected) - set(tensors)
    extra = set(tensors) - set(expected)
    differences = {name: {"expected": expected[name], "observed": tensors[name][0]}
                   for name in sorted(set(expected) & set(tensors)) if expected[name] != tensors[name][0]}
    observed = sum(math.prod(shape) for shape, _ in tensors.values())
    accounted = sum(math.prod(shape) for shape in expected.values())
    dtypes = Counter()
    for shape, dtype in tensors.values():
        dtypes[dtype] += math.prod(shape)
    return {
        "observed_elements": observed, "predicted_parameters": spec.params.total,
        "expected_shape_elements": accounted, "observed_tensor_count": len(tensors),
        "observed_bytes_by_tensor_dtype": {dtype: size * DTYPE_WIDTH[dtype] for dtype, size in sorted(dtypes.items())},
        "missing": sorted(missing), "extra": sorted(extra), "shape_differences": differences,
        "matches": not (missing or extra or differences) and observed == accounted == spec.params.total,
    }


def audit(entry: dict, prior: dict) -> dict:
    repo = entry["hf_id"]
    row = {"id": entry["id"], "hf_id": repo, "retrieved_utc": dt.datetime.now(dt.UTC).isoformat()}
    folder = OUT / "configs" / entry["id"]
    stage = "metadata"
    try:
        rev = prior.get("revision")
        suffix = f"/revision/{rev}" if rev and GIT_SHA.fullmatch(rev) else ""
        meta = json.loads(get(f"{HF}/api/models/{repo}{suffix}?blobs=true", 2**20))
        sha = meta["sha"]
        if not GIT_SHA.fullmatch(sha) or (suffix and sha != rev):
            raise ValueError("revisión ausente o distinta de la solicitada")
        base = f"{HF}/{repo}/resolve/{sha}"
        card = meta.get("cardData") or {}
        row.update(revision=sha, source=f"{base}/config.json", license=card.get("license"),
                   license_name=card.get("license_name"), license_link=card.get("license_link"))
        stage = "config"
        raw = get(row["source"], 2**20)
        obj = json.loads(raw)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_bytes(raw)
        row.update(sha256=digest(raw), bytes=len(raw))
        fields = obj.get("text_config", obj)
        row["catalog_fields"] = sorted(entry["config"])
        row["differences"] = {key: {"catalog": val, "original": fields.get(key), "present": key in fields}
                              for key, val in entry["config"].items() if fields.get(key) != val
                              and not (key == "model_type" and val == "gemma3" and fields.get(key) == "gemma3_text")}
        row["extra_fields"] = sorted(set(fields) - set(entry["config"]))
        a, b = spec_from_hf_config(entry["config"]), spec_from_hf_config(obj)
        row["derived_match"] = (a.params, a.layers, a.max_position_embeddings) == (b.params, b.layers, b.max_position_embeddings)
        stage = "tensors"
        names = {s["rfilename"]: s for s in meta["siblings"] if SHARD.fullmatch(s["rfilename"])}
        if not names:
            raise ValueError("no se publicaron shards SafeTensors reconocidos")
        tensors = {}
        shards = []
        for name in sorted(names):
            url = f"{base}/{name}"
            header = safetensors_header(url)
            actual, data_bytes = read_shapes(header)
            if set(tensors) & set(actual):
                raise ValueError("tensor presente en más de un shard")
            tensors.update(actual)
            path = folder / (name + ".header.json")
            path.write_bytes(header)
            lfs = names[name].get("lfs", {})
            expected_size = lfs.get("size") or names[name].get("size")
            if expected_size is not None and expected_size != len(header) + 8 + data_bytes:
                raise ValueError("tamaño de shard inconsistente con metadatos de Hugging Face")
            shards.append({"source": url, "file": path.name, "sha256": digest(header),
                           "data_bytes": data_bytes, "remote_size_bytes": expected_size,
                           "hf_lfs_sha256": lfs.get("sha256")})
        row["shards"] = shards
        row["tensors"] = compare_shapes(obj, b, tensors)
        row["status"] = "VERIFIED_SHAPES" if row["derived_match"] and row["tensors"]["matches"] else "REVIEW_REQUIRED"
    except (urllib.error.URLError, ValueError, KeyError, OSError, TypeError) as exc:
        # No persistir URL firmadas de la CDN ni credenciales.
        row.update(status="UNVERIFIED", stage=stage, error=type(exc).__name__)
        if isinstance(exc, urllib.error.HTTPError):
            row["http_status"] = exc.code
        elif isinstance(exc, (KeyError, ValueError)):
            row["error_detail"] = str(exc)
    if folder.is_dir():
        write_json(folder / "provenance.json", row)
    return row


def main() -> int:
    OUT.mkdir(exist_ok=True)
    manifest = OUT / "manifest.json"
    previous = {row["id"]: row for row in json.loads(manifest.read_text())} if manifest.exists() else {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda entry: audit(entry, previous.get(entry["id"], {})), CATALOG))
    for row in rows:
        fields = [row["id"], row["status"], row.get("stage"), row.get("http_status")]
        print(" ".join(str(field) for field in fields if field is not None), flush=True)
    write_json(manifest, rows)
    return int(any(row["status"] != "VERIFIED_SHAPES" for row in rows))


if __name__ == "__main__":
    sys.exit(main())
