from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from app.core.capacity import GPU_PRESETS, KV_DTYPE_BYTES, WEIGHT_DTYPE_BYTES, CapacityQuery, plan
from app.core.catalog import CATALOG, catalog_provenance, catalog_spec
from app.core.model_spec import spec_from_hf_config

router = APIRouter(tags=["capacity"])

WeightDtype = Literal["fp32", "bf16", "fp16", "fp8", "int8", "int4_g128"]
KvDtype = Literal["fp32", "fp16", "bf16", "fp8", "q8_0", "q4_0"]


class CapacityRequest(BaseModel):
    model_id: str | None = Field(strict=True, default="llama-3.1-8b", description="id del catálogo")
    hf_config: dict[str, Any] | None = Field(
        default=None, description="config.json de Hugging Face; tiene prioridad sobre model_id"
    )
    context_length: int = Field(strict=True, default=32768, ge=1, le=16_777_216)
    concurrency: int = Field(strict=True, default=1, ge=1, le=4096)
    vram_gib: float = Field(strict=True, default=16.0, gt=0, le=4096)
    weight_dtype: WeightDtype = "bf16"
    kv_dtype: KvDtype = "bf16"
    gpu_memory_utilization: float = Field(strict=True, default=0.90, gt=0, le=1)
    runtime_reserve_gib: float = Field(strict=True, default=0.0, ge=0, le=4096)
    block_size: int = Field(strict=True, default=16, ge=1, le=1024)

    @model_validator(mode="after")
    def _needs_model(self) -> "CapacityRequest":
        if self.hf_config is None and not self.model_id:
            raise ValueError("indique model_id o hf_config")
        if self.hf_config is not None and len(str(self.hf_config)) > 200_000:
            raise ValueError("hf_config demasiado grande")
        return self


@router.get("/capacity/catalog")
def capacity_catalog() -> dict[str, Any]:
    provenance = catalog_provenance()
    return {
        "models": [
            {
                "id": entry["id"],
                "label": entry["label"],
                "hf_id": entry["hf_id"],
                "published_params_billion": entry["published_params_billion"],
                "provenance": provenance.get(entry["id"]),
            }
            for entry in CATALOG
        ],
        "gpus": [preset.__dict__ for preset in GPU_PRESETS],
        "weight_dtypes": list(WEIGHT_DTYPE_BYTES),
        "kv_dtypes": list(KV_DTYPE_BYTES),
    }


@router.post("/capacity/plan")
def capacity_plan(payload: CapacityRequest) -> dict[str, Any]:
    try:
        if payload.hf_config is not None:
            spec = spec_from_hf_config(payload.hf_config)
        else:
            spec = catalog_spec(payload.model_id or "")
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    query = CapacityQuery(
        context_length=payload.context_length,
        concurrency=payload.concurrency,
        vram_gib=payload.vram_gib,
        weight_dtype=payload.weight_dtype,
        kv_dtype=payload.kv_dtype,
        gpu_memory_utilization=payload.gpu_memory_utilization,
        runtime_reserve_gib=payload.runtime_reserve_gib,
        block_size=payload.block_size,
    )
    try:
        return plan(spec, query).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
