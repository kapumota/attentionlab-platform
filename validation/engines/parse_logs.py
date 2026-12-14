"""Extrae de los logs de vLLM y llama.cpp las magnitudes que reportan los motores (nivel L2).

Formatos esperados (fijar versión del motor en validation/engines/VERSIONS.md):

vLLM (V1):
    Model loading took 14.9889 GiB and 4.21 seconds
    Available KV cache memory: 4.82 GiB
    GPU KV cache size: 39,488 tokens
    Maximum concurrency for 32,768 tokens per request: 1.21x

llama.cpp:
    llama_kv_cache_unified: size = 4096.00 MiB ( 32768 cells,  32 layers,  1/1 seqs), K (f16): 2048.00 MiB, V (f16): 2048.00 MiB
    (versiones nuevas usan el prefijo "llama_kv_cache:")
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from math import isfinite

_INT = r"([0-9]+(?:,[0-9]{3})*)"
_NUM = r"([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)"


def _f(text: str) -> float:
    value = float(text.replace(",", ""))
    if not isfinite(value):
        raise ValueError("magnitud de log no finita")
    return value


@dataclass
class VllmReport:
    weights_gib: float | None = None
    available_kv_gib: float | None = None
    kv_cache_tokens: int | None = None
    max_concurrency: float | None = None
    concurrency_context: int | None = None


def parse_vllm(log: str) -> VllmReport:
    rep = VllmReport()
    if m := re.search(rf"Model loading took {_NUM} GiB", log):
        rep.weights_gib = _f(m.group(1))
    if m := re.search(rf"Available KV cache memory: {_NUM} GiB", log):
        rep.available_kv_gib = _f(m.group(1))
    if m := re.search(rf"GPU KV cache size: {_INT} tokens", log):
        rep.kv_cache_tokens = int(m.group(1).replace(",", ""))
    if m := re.search(rf"Maximum concurrency for {_INT} tokens per request: {_NUM}x", log):
        rep.concurrency_context = int(m.group(1).replace(",", ""))
        rep.max_concurrency = _f(m.group(2))
    return rep


@dataclass
class LlamaCppReport:
    kv_mib: float | None = None
    cells: int | None = None
    layers: int | None = None
    k_type: str | None = None
    v_type: str | None = None
    k_mib: float | None = None
    v_mib: float | None = None


_LLAMA_RE = re.compile(
    r"llama_kv_cache\w*:\s+size\s*=\s*" + _NUM + r"\s*MiB\s*\(\s*(\d+)\s+cells,\s+(\d+)\s+layers"
    r".*?K\s*\((\w+)\):\s*" + _NUM + r"\s*MiB,\s*V\s*\((\w+)\):\s*" + _NUM + r"\s*MiB"
)


def parse_llamacpp(log: str) -> list[LlamaCppReport]:
    """Devuelve una entrada por cache (los modelos con SWA imprimen dos: global y local)."""
    reports = []
    for m in _LLAMA_RE.finditer(log):
        reports.append(
            LlamaCppReport(
                kv_mib=_f(m.group(1)),
                cells=int(m.group(2)),
                layers=int(m.group(3)),
                k_type=m.group(4),
                k_mib=_f(m.group(5)),
                v_type=m.group(6),
                v_mib=_f(m.group(7)),
            )
        )
    return reports
