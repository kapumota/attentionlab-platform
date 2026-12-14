"""Pruebas del planificador de capacidad (nivel L0, contabilidad exacta)."""

from __future__ import annotations

from fractions import Fraction

import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from app.core.capacity import (
    GIB,
    KV_DTYPE_BYTES,
    CapacityQuery,
    kv_bytes_per_sequence,
    kv_bytes_per_token_full,
    max_concurrency,
    max_context,
    plan,
    weight_bytes,
)
from app.core.catalog import CATALOG, catalog_spec
from app.core.model_spec import UnsupportedConfigError, spec_from_hf_config
from app.main import create_app


@pytest.mark.parametrize("entry", [e for e in CATALOG if e["published_params_billion"]], ids=lambda e: e["id"])
def test_param_count_matches_published_figure(entry):
    spec = catalog_spec(entry["id"])
    published = entry["published_params_billion"] * 1e9
    assert abs(spec.params.total - published) / published < 0.01


def test_llama31_8b_kv_bytes_per_token():
    # 32 capas x 2 (K,V) x 8 kv_heads x 128 head_dim x 2 bytes
    assert kv_bytes_per_token_full(catalog_spec("llama-3.1-8b"), "bf16") == 131072


def test_gemma_head_dim_is_not_hidden_over_heads():
    spec = catalog_spec("gemma-2-9b")
    assert spec.head_dim == 256
    assert spec.hidden_size // spec.num_attention_heads == 224


def test_deepseek_mla_caches_latent_plus_rope_without_factor_two():
    spec = catalog_spec("deepseek-v2-lite")
    assert all(layer.kind == "mla" for layer in spec.layers)
    assert all(layer.cached_values_per_token == 512 + 64 for layer in spec.layers)
    assert kv_bytes_per_token_full(spec, "bf16") == 27 * 576 * 2


def test_gemma2_alternates_sliding_and_global():
    spec = catalog_spec("gemma-2-9b")
    kinds = [layer.kind for layer in spec.layers]
    assert kinds[:4] == ["sliding", "full", "sliding", "full"]
    assert kinds.count("sliding") == 21


def test_gemma3_five_local_one_global():
    spec = catalog_spec("gemma-3-12b")
    globals_ = [i for i, layer in enumerate(spec.layers) if layer.kind == "full"]
    assert globals_ == [5, 11, 17, 23, 29, 35, 41, 47]


def test_sliding_layers_saturate_at_window():
    spec = catalog_spec("gemma-2-9b")
    per_layer = 2 * 8 * 256
    at_8k = kv_bytes_per_sequence(spec, 8192, "bf16")
    expected = 2 * per_layer * (21 * 4096 + 21 * 8192)
    assert at_8k == expected


def test_qwen_sliding_window_ignored_when_disabled():
    spec = catalog_spec("qwen2.5-7b")
    assert all(layer.kind == "full" for layer in spec.layers)


def test_ggml_kv_types_include_block_scale():
    assert KV_DTYPE_BYTES["q8_0"] == Fraction(34, 32)
    assert KV_DTYPE_BYTES["q4_0"] == Fraction(18, 32)


def test_paging_rounds_up_to_block():
    spec = catalog_spec("llama-3.2-1b")
    assert kv_bytes_per_sequence(spec, 17, "bf16", 16) == kv_bytes_per_sequence(spec, 32, "bf16", 1)


def test_int4_keeps_embeddings_in_16_bits():
    spec = catalog_spec("llama-3.1-8b")
    w = weight_bytes(spec, "int4_g128")
    p = spec.params
    assert w > Fraction(1, 2) * p.total
    assert w < 2 * (p.embedding + p.lm_head + p.norms) + p.linear_in_blocks


def test_8b_bf16_does_not_fit_16gib():
    result = plan(catalog_spec("llama-3.1-8b"), CapacityQuery(context_length=8192, vram_gib=16))
    assert not result.fits
    assert result.max_concurrency_at_context == 0
    assert "pesos" in result.verdict


def test_every_quantity_has_validation_level():
    result = plan(catalog_spec("qwen2.5-1.5b"), CapacityQuery(context_length=4096)).to_dict()
    for key in ("usable_gib", "weights_gib", "kv_gib", "free_gib", "kv_bytes_per_token"):
        assert result[key]["validation_level"] == "L0"
    assert result["not_modeled"]


def test_unsupported_model_type_is_rejected():
    with pytest.raises(UnsupportedConfigError):
        spec_from_hf_config({"model_type": "mamba", "num_hidden_layers": 2})


def test_kv_heads_must_divide_heads():
    cfg = dict(next(e for e in CATALOG if e["id"] == "llama-3.2-1b")["config"])
    cfg["num_key_value_heads"] = 6
    with pytest.raises(UnsupportedConfigError):
        spec_from_hf_config(cfg)


model_ids = st.sampled_from([e["id"] for e in CATALOG])


@settings(max_examples=60, deadline=None)
@given(
    model_id=model_ids,
    vram=st.sampled_from([16, 24, 40, 80]),
    n=st.integers(min_value=1, max_value=16),
    kv=st.sampled_from(list(KV_DTYPE_BYTES)),
    wd=st.sampled_from(["bf16", "fp8", "int4_g128"]),
)
def test_max_context_is_tight(model_id, vram, n, kv, wd):
    spec = catalog_spec(model_id)
    q = CapacityQuery(context_length=1, concurrency=n, vram_gib=vram, kv_dtype=kv, weight_dtype=wd)
    t = max_context(spec, q)
    budget = Fraction(str(vram)) * GIB * Fraction("0.9") - weight_bytes(spec, wd)
    if t == 0:
        assert budget <= 0 or n * kv_bytes_per_sequence(spec, 1, kv, 16) > budget
        return
    if t >= 1 << 24:
        return
    assert n * kv_bytes_per_sequence(spec, t, kv, 16) <= budget
    assert n * kv_bytes_per_sequence(spec, t + 1, kv, 16) > budget


@settings(max_examples=60, deadline=None)
@given(model_id=model_ids, t=st.integers(min_value=1, max_value=200_000), vram=st.sampled_from([24, 80]))
def test_max_concurrency_is_tight(model_id, t, vram):
    spec = catalog_spec(model_id)
    q = CapacityQuery(context_length=t, vram_gib=vram, weight_dtype="int4_g128")
    n = max_concurrency(spec, q)
    budget = Fraction(str(vram)) * GIB * Fraction("0.9") - weight_bytes(spec, "int4_g128")
    per_seq = kv_bytes_per_sequence(spec, t, "bf16", 16)
    assert n * per_seq <= budget
    assert (n + 1) * per_seq > budget


def test_api_plan_catalog_and_raw_config():
    client = TestClient(create_app())
    catalog = client.get("/api/capacity/catalog").json()
    assert {m["id"] for m in catalog["models"]} == {e["id"] for e in CATALOG}

    r = client.post("/api/capacity/plan", json={"model_id": "qwen2.5-7b", "vram_gib": 24, "context_length": 32768})
    assert r.status_code == 200
    assert r.json()["fits"] is True

    raw = next(e for e in CATALOG if e["id"] == "llama-3.2-3b")["config"]
    r = client.post("/api/capacity/plan", json={"hf_config": raw, "context_length": 4096})
    assert r.status_code == 200

    r = client.post("/api/capacity/plan", json={"hf_config": {"model_type": "bert"}})
    assert r.status_code == 422
    r = client.post("/api/capacity/plan", json={"model_id": "no-existe"})
    assert r.status_code == 422


def test_public_api_is_only_capacity_estimator_and_health():
    client = TestClient(create_app())
    paths = {p for p in client.get("/openapi.json").json()["paths"] if p.startswith("/api/")}
    assert paths == {"/api/health", "/api/capacity/catalog", "/api/capacity/plan", "/api/llm/estimate"}
