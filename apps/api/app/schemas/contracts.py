"""Contratos de la API pública.

El planificador de capacidad define sus propios modelos en ``app/routers/capacity.py``.
Aquí quedan el estimador lógico del artículo (``/api/llm/estimate``) y la salud del servicio.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Precision = Literal["fp32", "fp16", "bf16", "int8", "int4"]


class LLMEstimateRequest(BaseModel):
    num_layers: int = Field(default=12, ge=1, le=256)
    dimension: int = Field(default=768, ge=64, le=32768)
    query_heads: int = Field(default=8, ge=1, le=256)
    kv_heads: int = Field(default=2, ge=1, le=256)
    mla_rank: int = Field(default=64, ge=1, le=8192)
    context_length: int = Field(default=8192, ge=128, le=1048576)
    batch_size: int = Field(default=1, ge=1, le=128)
    precision: Precision = "fp16"
    rope: bool = True

    @model_validator(mode="after")
    def mla_rank_must_compress_dimension(self) -> LLMEstimateRequest:
        """Exige una representación latente estrictamente menor que d."""
        if self.mla_rank >= self.dimension:
            raise ValueError(
                "mla_rank debe ser menor que dimension para la aproximación de cache latente"
            )
        return self


class LLMEstimateResponse(BaseModel):
    kv_cache_mha_gb: float
    kv_cache_gqa_gb: float
    kv_cache_mla_gb: float
    gqa_vs_mha_ratio: float
    mla_vs_gqa_ratio: float
    long_context_relations_millions: float
    notes: list[str]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    mode: Literal["docker-space", "local"]
