"""Comparación de páginas por grupo; el total reservado se conserva aparte."""
from __future__ import annotations

import re

from app.core.capacity import KV_DTYPE_BYTES


def compare_groups(spec, layout: dict, kv_dtype: str) -> list[dict]:
    if layout.get("schema") != 1 or layout.get("tensor_parallel") != 1 or layout.get("engine") not in {"vllm", "llamacpp"}:
        raise ValueError("esquema de grupos o paralelismo no soportado")
    groups = layout["groups"]
    if not isinstance(groups, list) or not groups:
        raise ValueError("faltan grupos")
    membership: set[int] = set()
    rows = []
    for group in groups:
        names = group["layers"]
        size = group["block_size"]
        observed = group["page_bytes_per_layer"]
        kind = group["kind"]
        window = group.get("window")
        if (not isinstance(names, list) or not names or type(size) is not int or size < 1
                or type(observed) is not int or observed < 1 or group["dtype"] != kv_dtype):
            raise ValueError("grupo vacío o página/dtype inválido")
        expected = set()
        for name in names:
            match = re.fullmatch(r"(?:model\.)?layers\.(\d+)\.self_attn(?:\.attn)?", name)
            index = int(match[1]) if match else -1
            if not 0 <= index < spec.num_layers or index in membership:
                raise ValueError("capa duplicada o no identificable")
            membership.add(index)
            layer = spec.layers[index]
            if layer.kind != kind or layer.window != window:
                raise ValueError("layout distinto del catálogo L0")
            expected.add(layer.cached_values_per_token * size * KV_DTYPE_BYTES[kv_dtype])
        if len(expected) != 1:
            raise ValueError("el grupo contiene páginas esperadas de tamaños diferentes")
        predicted = expected.pop()
        rows.append({"layers": names, "kind": kind, "window": window, "dtype": kv_dtype, "block_size": size,
                     "predicted_page_bytes_per_layer_L0": float(predicted), "reported_page_bytes_per_layer_L2": observed,
                     "relative_residual": float((predicted - observed) / observed)})
    if len(membership) != spec.num_layers:
        raise ValueError("layout incompleto")
    return rows


def llama_layout(reports, spec, dtype: str, cells: int) -> dict:
    """Asocia líneas solo cuando capas/celdas hacen la correspondencia única."""
    expected = {}
    for index, layer in enumerate(spec.layers):
        if layer.kind == "mla":
            raise ValueError("el log llama.cpp no identifica un latente MLA comprimido")
        expected.setdefault((layer.kind, layer.window), []).append(f"layers.{index}.self_attn")
    if len(expected) != len(reports):
        raise ValueError("el log no separa los grupos esperados")
    groups = []
    aliases = {"f16": "fp16", "f32": "fp32"}
    for report in reports:
        if not report.cells or not report.layers or not report.kv_mib:
            raise ValueError("tamaño, cantidad de celdas o capas inválidos")
        if aliases.get(report.k_type, report.k_type) != dtype or aliases.get(report.v_type, report.v_type) != dtype:
            raise ValueError("dtype K/V del log distinto del declarado")
        candidates = [key for key, members in expected.items()
                      if len(members) == report.layers and
                      (len(reports) == 1 or (key[0] == "full" and report.cells >= cells)
                       or (key[0] == "sliding" and report.cells < cells))]
        if len(candidates) != 1:
            raise ValueError("identidad de grupo llama.cpp ambigua")
        key = candidates[0]
        # MiB en el log se imprime redondeado. No inferir un contador exacto por página.
        groups.append({"kind": key[0], "window": key[1], "layers": expected.pop(key),
                       "cells": report.cells, "reported_mib_L2": report.kv_mib})
    return {"schema": 1, "engine": "llamacpp", "tensor_parallel": 1, "groups": groups}
