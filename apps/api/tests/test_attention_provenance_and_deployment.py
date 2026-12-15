import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import runpy

import pytest

from app.core.capacity import plan as legacy_plan
from attentionlab_core import plan

ROOT = Path(__file__).resolve().parents[3]


def test_standalone_calculator_and_web_use_same_implementation():
    assert legacy_plan is plan
    assert plan.__module__ == "attentionlab_core.capacity"


def test_attention_capture_is_tied_to_weights_and_numerically_causal():
    stream = ROOT / "apps/web/src/data/real-attention.json"
    data = json.loads(stream.read_text(encoding="utf-8"))
    assert hashlib.sha256(stream.read_bytes()).hexdigest() == "227079fec46da1148ea24f737f6e2fa437844806f8145eb87f6537cf102770f2"
    model = json.loads((ROOT / "models/configs/qwen2.5-0.5b/provenance.json").read_text())
    assert data["revision"] == model["revision"]
    assert data["sha256"]["config.json"] == model["sha256"]
    assert data["sha256"]["model.safetensors"] == model["shards"][0]["hf_lfs_sha256"]
    assert len(data["examples"]) == 2
    for example in data["examples"]:
        count = len(example["tokens"])
        assert count > 1 and len(example["layers"]) == 24
        assert example["layers"][0][0] != example["layers"][23][13]
        for layer in example["layers"]:
            assert len(layer) == 14
            for matrix in layer:
                assert len(matrix) == count
                for i, row in enumerate(matrix):
                    assert len(row) == count
                    assert all(math.isfinite(p) and 0 <= p <= 1 for p in row)
                    assert sum(row) == pytest.approx(1.0, abs=1e-6)
                    assert all(p == 0 for p in row[i+1:])


def test_stage_has_runtime_dependencies_and_commit_pin(tmp_path):
    deploy = runpy.run_path(str(ROOT / "scripts/deploy-hf-space.py"))
    target = tmp_path / "snapshot"
    source_sha = "a" * 40
    paths = deploy["stage_snapshot"](ROOT, target, source_sha)
    assert "apps/api/attentionlab_core/capacity.py" in paths
    assert "apps/web/src/data/real-attention.json" in paths
    assert "paper/lara_avila.tex" not in paths and "evidence/v3/llamacpp-cpu/engine.log" not in paths
    assert json.loads((target / "apps/web/public/release.json").read_text()) == {"source_sha": source_sha}
    api = Mock()
    api.repo_info.return_value = SimpleNamespace(sha="b" * 40)
    deploy["upload"](api, "owner/test-space", target, source_sha)
    assert api.upload_folder.call_args.kwargs["parent_commit"] == "b" * 40
    assert api.upload_folder.call_args.kwargs["revision"] == "main"
    assert api.upload_folder.call_args.kwargs["delete_patterns"] == ["apps/*", "models/*"]
