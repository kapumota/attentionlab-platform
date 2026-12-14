import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.capacity import CapacityQuery, plan, weight_bytes
from app.core.catalog import CATALOG, catalog_spec
from app.core.model_spec import UnsupportedConfigError, spec_from_hf_config
from app.main import create_app
from validation.engines.groups import compare_groups, llama_layout
from validation.engines.nvml_sampler import gpu_value
from validation.engines.parse_logs import parse_llamacpp, parse_vllm

ROOT = Path(__file__).resolve().parents[3]
client = TestClient(create_app())
base_config = CATALOG[0]["config"]


@pytest.mark.parametrize("payload", [
    b'{"context_length":true}', b'{"concurrency":"1"}', b'{"vram_gib":NaN}',
    b'{"gpu_memory_utilization":Infinity}', b'{"block_size":1.5}'
])
def test_capacity_rejects_type_coercion_and_non_finite_json(payload):
    response = client.post("/api/capacity/plan", content=payload, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert "input" not in response.json()["detail"][0]


def test_body_limit_precedes_json_parsing_for_chunked_requests():
    response = client.post("/api/capacity/plan", content=iter([b"a" * 200_000, b"b" * 80_000]),
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 413


@pytest.mark.parametrize("override", [
    {"architectures": ["Qwen2ForSequenceClassification"]},
    {"vision_config": {}}, {"text_config": base_config}, {"model_type": ["qwen2"]}
])
def test_architectures_cannot_bypass_model_type(override):
    with pytest.raises(UnsupportedConfigError):
        spec_from_hf_config({**base_config, **override})


def test_weights_keep_qwen_biases_and_norms_in_16_bits():
    spec = catalog_spec("qwen2.5-0.5b")
    expected_bias = 24 * (14 + 2 * 2) * 64
    assert spec.params.other == expected_bias
    assert weight_bytes(spec, "int8") == spec.params.total + spec.params.embedding + spec.params.norms + expected_bias


def test_capacity_decimal_fit_boundary():
    spec = catalog_spec("qwen2.5-0.5b")
    query = CapacityQuery(16, vram_gib=2, weight_dtype="int4_g128", runtime_reserve_gib=1.3729782581329346)
    report = plan(spec, query)
    assert not report.memory_fits
    assert report.max_concurrency_at_context == 0


@pytest.mark.parametrize("model", ["gemma-2-9b", "deepseek-v2-lite"])
def test_l2_group_partition_and_layout(model):
    spec = catalog_spec(model)
    by_kind = {}
    for i, layer in enumerate(spec.layers):
        group = by_kind.setdefault(layer.kind, {
            "layers": [], "dtype": "bf16", "kind": layer.kind, "window": layer.window,
            "page_bytes_per_layer": layer.cached_values_per_token * 2 * 16, "block_size": 16,
        })
        group["layers"].append(f"model.layers.{i}.self_attn.attn")
    layout = {"schema": 1, "engine": "vllm", "tensor_parallel": 1, "groups": list(by_kind.values())}
    assert all(row["relative_residual"] == 0 for row in compare_groups(spec, layout, "bf16"))
    first = layout["groups"][0]
    first["layers"].append(first["layers"][0])
    with pytest.raises(ValueError, match="duplicada"):
        compare_groups(spec, layout, "bf16")


def test_llama_groups_use_cells_to_disambiguate_swa():
    log = "\n".join(
        f"llama_kv_cache: size = {mib:.2f} MiB ({n} cells, 21 layers), K (f16): {mib/2:.2f} MiB, V (f16): {mib/2:.2f} MiB"
        for n, mib in [(4096,672),(8192,1344)]
    )
    spec = catalog_spec("gemma-2-9b")
    parsed = parse_llamacpp(log)
    layout = llama_layout(parsed, spec, "fp16", 8192)
    assert [row["kind"] for row in layout["groups"]] == ["sliding", "full"]
    with pytest.raises(ValueError, match="ambigua"):
        llama_layout(parsed, spec, "fp16", 2048)
    assert parse_vllm("GPU KV cache size: 2.5 tokens").kv_cache_tokens is None


def test_nvml_unavailable_process_memory_is_missing_not_zero():
    assert gpu_value(15, 20) == 15
    assert gpu_value(2**64-1, 20) is None


def test_catalog_header_hashes_and_shapes_offline():
    spec = importlib.util.spec_from_file_location("hf_audit", ROOT / "scripts/verify-hf-configs.py")
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    rows = json.loads((ROOT / "models/manifest.json").read_text())
    assert len(rows) == len(CATALOG)
    verified = [row for row in rows if row["status"] == "VERIFIED_SHAPES"]
    assert verified
    for row in verified:
        folder = ROOT / "models/configs" / row["id"]
        config = (folder / "config.json").read_bytes()
        assert hashlib.sha256(config).hexdigest() == row["sha256"]
        obj = json.loads(config)
        tensors = {}
        for item in row["shards"]:
            raw = (folder / item["file"]).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == item["sha256"]
            shapes, data_bytes = verifier.read_shapes(raw)
            assert not set(tensors) & set(shapes)
            assert data_bytes == item["data_bytes"]
            tensors.update(shapes)
        assert verifier.compare_shapes(obj, spec_from_hf_config(obj), tensors) == row["tensors"]


def test_public_health_has_only_status_version_and_mode():
    assert set(client.get("/api/health").json()) == {"status", "version", "mode"}
