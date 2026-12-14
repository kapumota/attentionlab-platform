"""Exporta el catálogo y casos de paridad para el frontend.

Python es la fuente de verdad. El frontend recalcula en el navegador con una
copia en TypeScript, y ``npm run check`` verifica que ambos coincidan caso a
caso contra ``parity-fixtures.json``.

    PYTHONPATH=apps/api python scripts/export-model-catalog.py
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

from app.core.capacity import GPU_PRESETS, KV_DTYPE_BYTES, WEIGHT_DTYPE_BYTES, CapacityQuery, plan
from app.core.catalog import CATALOG, catalog_provenance, catalog_spec

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "apps" / "web" / "src" / "data"


def catalog_payload() -> dict:
    return {
        "generated_by": "scripts/export-model-catalog.py",
        "models": [{**entry, "provenance": catalog_provenance().get(entry["id"])} for entry in CATALOG],
        "gpus": [p.__dict__ for p in GPU_PRESETS],
        "weight_dtype_bytes": {k: [v.numerator, v.denominator] for k, v in WEIGHT_DTYPE_BYTES.items()},
        "kv_dtype_bytes": {k: [v.numerator, v.denominator] for k, v in KV_DTYPE_BYTES.items()},
    }


def parity_cases() -> list[dict]:
    cases = []
    grid = itertools.product(
        [e["id"] for e in CATALOG],
        [(4096, 1), (32768, 4), (131072, 1)],
        [("bf16", "bf16", 24.0), ("int4_g128", "q8_0", 16.0), ("fp8", "fp8", 80.0)],
    )
    queries = [(model_id, CapacityQuery(context_length=t, concurrency=n, vram_gib=vram, weight_dtype=wd, kv_dtype=kd))
               for model_id, (t, n), (wd, kd, vram) in grid]
    queries.extend([
        ("qwen2.5-0.5b", CapacityQuery(16, vram_gib=2, weight_dtype="int4_g128", runtime_reserve_gib=1.3729782581329346)),
        ("qwen2.5-0.5b", CapacityQuery(16, vram_gib=2, weight_dtype="int4_g128", runtime_reserve_gib=1.3729782581329344)),
        ("gemma-2-9b", CapacityQuery(8192, vram_gib=48, block_size=33)),
        ("deepseek-v2-lite", CapacityQuery(131071, vram_gib=48, block_size=33)),
    ])
    for model_id, q in queries:
        r = plan(catalog_spec(model_id), q)
        cases.append(
            {
                "model_id": model_id,
                "query": q.__dict__,
                "expected": {
                    "fits": r.fits,
                    "mha_equivalent_kv_gib": r.mha_equivalent_kv_gib.value,
                    "kv_reduction_vs_mha": r.kv_reduction_vs_mha,
                    "status": r.status,
                    "memory_fits": r.memory_fits,
                    "max_context_memory_only": r.max_context_memory_only,
                    "weights_gib": r.weights_gib.value,
                    "kv_gib": r.kv_gib.value,
                    "free_gib": r.free_gib.value,
                    "kv_bytes_per_token": r.kv_bytes_per_token.value,
                    "max_context_at_concurrency": r.max_context_at_concurrency,
                    "max_concurrency_at_context": r.max_concurrency_at_context,
                    "total_params_billion": r.total_params_billion,
                },
            }
        )
    return cases


def render() -> dict[Path, str]:
    return {
        OUT / "model-catalog.json": json.dumps(catalog_payload(), indent=2, ensure_ascii=False) + "\n",
        OUT / "parity-fixtures.json": json.dumps(parity_cases(), indent=1, ensure_ascii=False) + "\n",
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for path, text in render().items():
        path.write_text(text, encoding="utf-8")
        print(f"escrito {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
