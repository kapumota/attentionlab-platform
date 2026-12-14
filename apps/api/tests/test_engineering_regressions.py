"""Regresiones de la auditoría: capacidad, referencia MHA y superficie HTTP."""
import copy

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.catalog import CATALOG, catalog_spec
from app.core.http_limits import RequestRateLimit
from app.main import create_app
from attentionlab_core import CapacityQuery, plan, spec_from_hf_config


def test_deepseek_v2_mha_reference():
    spec = catalog_spec('deepseek-v2-lite')
    assert spec.mha_equivalent_values_per_token == 27 * 5120
    report = plan(spec, CapacityQuery(4096, vram_gib=80))
    assert report.kv_reduction_vs_mha == pytest.approx(0.8875)
    assert spec.layers[0].cached_values_per_token == 576


def test_deepseek_v3_uses_distinct_key_value_dimensions():
    # Dimensiones MLA de V3; no se afirma que este config modificado sea un checkpoint verificado.
    cfg = copy.deepcopy(next(x['config'] for x in CATALOG if x['id'] == 'deepseek-v2-lite'))
    cfg.update(model_type='deepseek_v3', hidden_size=7168, num_attention_heads=128,
               num_key_value_heads=128, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128)
    spec = spec_from_hf_config(cfg)
    assert spec.mha_equivalent_values_per_token == spec.num_layers * 128 * (128+64+128)
    assert plan(spec, CapacityQuery(4096, vram_gib=80)).kv_reduction_vs_mha == pytest.approx(0.985938, abs=1e-6)


def test_text_scope_and_rope_are_visible_in_result():
    cfg = next(x['config'] for x in CATALOG if x['id'] == 'gemma-3-12b')
    nested = {'model_type':'gemma3', 'text_config': {**cfg, 'rope_scaling': {'factor':4}}, 'vision_config': {}}
    spec = spec_from_hf_config(nested)
    report = plan(spec, CapacityQuery(4096, vram_gib=80))
    assert report.fits and 'checkpoint multimodal' in report.verdict
    assert any('RoPE scaling' in n for n in report.notes)
    assert spec.max_position_embeddings == cfg['max_position_embeddings']
    assert 'checkpoint multimodal' in plan(catalog_spec('gemma-3-12b'), CapacityQuery(4096)).verdict


def test_zero_reserve_does_not_promise_physical_fit():
    r = plan(catalog_spec('qwen2.5-7b'), CapacityQuery(32768, weight_dtype='int4_g128'))
    assert r.fits and r.status == 'FEASIBLE_L0_CONDITIONAL'
    assert 'ejecución física no confirmada' in r.verdict and 'Reserva cero' in r.verdict
    assert r.max_concurrency_at_context == 5


def test_rate_limit_ignores_forged_client_header(monkeypatch):
    import app.core.http_limits as limits
    clock = [0.0]
    monkeypatch.setattr(limits, 'monotonic', lambda: clock[0])
    app = FastAPI()
    app.add_middleware(RequestRateLimit, per_peer=2, total=3, window=60)
    @app.post('/api/test')
    def endpoint(): return {'ok': True}
    a = TestClient(app, client=('192.0.2.1', 1000))
    b = TestClient(app, client=('192.0.2.2', 1000))
    assert a.post('/api/test').status_code == 200
    assert a.post('/api/test', headers={'X-Forwarded-For':'203.0.113.1'}).status_code == 200
    blocked = a.post('/api/test', headers={'X-Forwarded-For':'203.0.113.2'})
    assert blocked.status_code == 429 and blocked.headers['Retry-After'] == '60'
    assert b.post('/api/test').status_code == 200
    assert b.post('/api/test').status_code == 429
    clock[0] = 60.0
    assert a.post('/api/test').status_code == 200


def test_cors_is_explicit(monkeypatch):
    monkeypatch.setenv('ATTENTIONLAB_CORS_ORIGINS', 'https://allowed.example')
    client = TestClient(create_app())
    assert client.get('/api/health', headers={'Origin':'https://allowed.example'}).headers['Access-Control-Allow-Origin'] == 'https://allowed.example'
    assert 'Access-Control-Allow-Origin' not in client.get('/api/health', headers={'Origin':'https://other.example'}).headers
    monkeypatch.setenv('ATTENTIONLAB_CORS_ORIGINS', '*')
    with pytest.raises(ValueError): create_app()
