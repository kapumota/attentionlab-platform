from __future__ import annotations

from app.schemas import LLMEstimateRequest, LLMEstimateResponse

_BYTES_BY_PRECISION = {
    "fp32": 4,
    "fp16": 2,
    "bf16": 2,
    "int8": 1,
    "int4": 0.5,
}


def estimate_llm_costs(req: LLMEstimateRequest) -> LLMEstimateResponse:
    bytes_per_value = _BYTES_BY_PRECISION[req.precision]
    safe_heads = max(1, req.query_heads)
    safe_kv_heads = min(req.kv_heads, safe_heads)

    kv_mha_gb = req.num_layers * req.context_length * 2 * req.dimension * bytes_per_value * req.batch_size / 1e9
    kv_gqa_gb = kv_mha_gb * (safe_kv_heads / safe_heads)
    kv_mla_gb = req.num_layers * req.context_length * 2 * req.mla_rank * bytes_per_value * req.batch_size / 1e9
    relations = (req.context_length * req.context_length) / 1e6

    notes = [
        "Almacenamiento lógico de KV cache en GB decimales (Ecuaciones 1 a 5 del artículo); no es memoria pico de GPU.",
        "Para un modelo real con pesos, ventanas por capa y MLA exacto use /api/capacity/plan.",
        "GQA reduce KV cache compartiendo claves/valores entre query heads.",
        "Los campos mla_* representan un proxy latente idealizado de rango r y no una implementación exacta de MLA.",
    ]
    if req.kv_heads > req.query_heads:
        notes.append(f"kv_heads={req.kv_heads} excede query_heads={req.query_heads}; se normalizó a {safe_kv_heads}.")
    elif safe_heads % safe_kv_heads != 0:
        notes.append("query_heads no es múltiplo de kv_heads; ningún modelo real usa esa agrupación.")
    if req.rope:
        notes.append("RoPE activado como codificación posicional conceptual.")

    return LLMEstimateResponse(
        kv_cache_mha_gb=round(kv_mha_gb, 6),
        kv_cache_gqa_gb=round(kv_gqa_gb, 6),
        kv_cache_mla_gb=round(kv_mla_gb, 6),
        gqa_vs_mha_ratio=round(kv_gqa_gb / max(kv_mha_gb, 1e-9), 6),
        mla_vs_gqa_ratio=round(kv_mla_gb / max(kv_gqa_gb, 1e-9), 6),
        long_context_relations_millions=round(relations, 3),
        notes=notes,
    )
