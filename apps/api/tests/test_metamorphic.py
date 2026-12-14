"""Pruebas metamórficas del planificador: relaciones entre corridas, no valores fijos."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app.core.capacity import GIB, CapacityQuery, kv_bytes_per_sequence, plan, weight_bytes
from app.core.catalog import CATALOG, catalog_provenance, catalog_spec
from app.core.model_spec import spec_from_hf_config

FULL_ONLY = [e["id"] for e in CATALOG if all(l.kind != "sliding" for l in catalog_spec(e["id"]).layers)]
WITH_SLIDING = [e["id"] for e in CATALOG if any(l.kind == "sliding" for l in catalog_spec(e["id"]).layers)]
ROOT = Path(__file__).resolve().parents[3]


@settings(max_examples=40, deadline=None)
@given(model_id=st.sampled_from(FULL_ONLY), t=st.integers(1, 1 << 18))
def test_doubling_context_doubles_kv_without_sliding(model_id, t):
    spec = catalog_spec(model_id)
    assert kv_bytes_per_sequence(spec, 2 * t, "bf16") == 2 * kv_bytes_per_sequence(spec, t, "bf16")


@settings(max_examples=30, deadline=None)
@given(model_id=st.sampled_from(WITH_SLIDING), extra=st.integers(1, 1 << 16))
def test_sliding_layers_stop_growing_after_window(model_id, extra):
    spec = catalog_spec(model_id)
    w = max(layer.window for layer in spec.layers if layer.kind == "sliding")
    full_values = sum(layer.cached_values_per_token for layer in spec.layers if layer.kind == "full")
    growth = kv_bytes_per_sequence(spec, w + extra, "bf16") - kv_bytes_per_sequence(spec, w, "bf16")
    assert growth == 2 * full_values * extra


@pytest.mark.parametrize("model_id", ["llama-3.1-8b", "qwen3-8b", "mistral-7b-v0.3"])
def test_halving_kv_heads_halves_kv(model_id):
    cfg = dict(next(e for e in CATALOG if e["id"] == model_id)["config"])
    base = spec_from_hf_config(cfg)
    cfg["num_key_value_heads"] = cfg["num_key_value_heads"] // 2
    cfg.setdefault("head_dim", base.head_dim)
    half = spec_from_hf_config(cfg)
    assert 2 * kv_bytes_per_sequence(half, 4096, "bf16") == kv_bytes_per_sequence(base, 4096, "bf16")


@settings(max_examples=30, deadline=None)
@given(model_id=st.sampled_from([e["id"] for e in CATALOG]), n=st.integers(1, 64), t=st.integers(1, 8192))
def test_kv_is_linear_in_concurrency_and_weights_ignore_context(model_id, n, t):
    spec = catalog_spec(model_id)
    one = plan(spec, CapacityQuery(context_length=t, concurrency=1, vram_gib=80))
    many = plan(spec, CapacityQuery(context_length=t, concurrency=n, vram_gib=80))
    exact = n * kv_bytes_per_sequence(spec, t, "bf16", 16) / GIB
    assert many.kv_gib.value == pytest.approx(float(exact), abs=6e-5)
    assert many.weights_gib.value == one.weights_gib.value


@pytest.mark.parametrize("model_id", [e["id"] for e in CATALOG])
def test_fp8_kv_is_half_of_bf16(model_id):
    spec = catalog_spec(model_id)
    assert 2 * kv_bytes_per_sequence(spec, 4096, "fp8") == kv_bytes_per_sequence(spec, 4096, "bf16")
    assert weight_bytes(spec, "fp8") < weight_bytes(spec, "bf16")


def test_verdicts_agree_in_number():
    spec = catalog_spec("qwen2.5-7b")
    one = plan(spec, CapacityQuery(context_length=32768, vram_gib=16, weight_dtype="int4_g128")).verdict
    assert "1 secuencia de 32k tokens usa " in one
    none = plan(spec, CapacityQuery(context_length=32768, vram_gib=16)).verdict
    assert "no cabe ninguna secuencia" in none and "1 secuencia cabría" in none
    assert "secuencia(s)" not in one + none


def test_unknown_context_limit_is_not_reported_as_exceeded():
    cfg = {k: v for k, v in next(e for e in CATALOG if e["id"] == "qwen2.5-0.5b")["config"].items()
           if k != "max_position_embeddings"}
    r = plan(spec_from_hf_config(cfg), CapacityQuery(context_length=1024))
    assert r.verdict.startswith("Sin veredicto") and not r.fits


def test_default_model_is_verified():
    app_tsx = (ROOT / "apps/web/src/App.tsx").read_text(encoding="utf-8")
    default = app_tsx.split('DEFAULT_MODEL_ID = "', 1)[1].split('"', 1)[0]
    assert catalog_provenance()[default]["status"] == "VERIFIED_SHAPES"


def test_space_snapshot_has_no_binaries():
    spec = importlib.util.spec_from_file_location("deploy", ROOT / "scripts" / "deploy-hf-space.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    files = module.selected_files()
    module.check(files)
    assert not any(f.startswith(("assets/", "paper/", "evidence/", "apps/web/legacy/")) for f in files)
