"""Catálogo de modelos reales con los campos relevantes de su ``config.json``.

Cada entrada conserva los nombres de campo originales de Hugging Face para que
``spec_from_hf_config`` sea el único traductor. ``published_params_billion`` es
la cifra publicada por el autor del modelo y se usa solo como prueba cruzada
del contador de parámetros.

Fuente de verdad: este archivo. ``scripts/export-model-catalog.py`` genera
``apps/web/src/data/model-catalog.json`` y una prueba verifica que estén
sincronizados.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any

from app.core.model_spec import ModelSpec, spec_from_hf_config

CATALOG: list[dict[str, Any]] = [
    {
        "id": "qwen2.5-0.5b",
        "label": "Qwen2.5 0.5B",
        "hf_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "published_params_billion": 0.49,
        "config": {
            "model_type": "qwen2", "num_hidden_layers": 24, "hidden_size": 896,
            "intermediate_size": 4864, "num_attention_heads": 14, "num_key_value_heads": 2,
            "vocab_size": 151936, "tie_word_embeddings": True, "use_sliding_window": False,
            "max_position_embeddings": 32768,
        },
    },
    {
        "id": "llama-3.2-1b",
        "label": "Llama 3.2 1B",
        "hf_id": "meta-llama/Llama-3.2-1B-Instruct",
        "published_params_billion": 1.24,
        "config": {
            "model_type": "llama", "num_hidden_layers": 16, "hidden_size": 2048,
            "intermediate_size": 8192, "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 64, "vocab_size": 128256, "tie_word_embeddings": True,
            "max_position_embeddings": 131072,
        },
    },
    {
        "id": "qwen2.5-1.5b",
        "label": "Qwen2.5 1.5B",
        "hf_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "published_params_billion": 1.54,
        "config": {
            "model_type": "qwen2", "num_hidden_layers": 28, "hidden_size": 1536,
            "intermediate_size": 8960, "num_attention_heads": 12, "num_key_value_heads": 2,
            "vocab_size": 151936, "tie_word_embeddings": True, "use_sliding_window": False,
            "max_position_embeddings": 32768,
        },
    },
    {
        "id": "llama-3.2-3b",
        "label": "Llama 3.2 3B",
        "hf_id": "meta-llama/Llama-3.2-3B-Instruct",
        "published_params_billion": 3.21,
        "config": {
            "model_type": "llama", "num_hidden_layers": 28, "hidden_size": 3072,
            "intermediate_size": 8192, "num_attention_heads": 24, "num_key_value_heads": 8,
            "head_dim": 128, "vocab_size": 128256, "tie_word_embeddings": True,
            "max_position_embeddings": 131072,
        },
    },
    {
        "id": "mistral-7b-v0.3",
        "label": "Mistral 7B v0.3",
        "hf_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "published_params_billion": 7.25,
        "config": {
            "model_type": "mistral", "num_hidden_layers": 32, "hidden_size": 4096,
            "intermediate_size": 14336, "num_attention_heads": 32, "num_key_value_heads": 8,
            "vocab_size": 32768, "tie_word_embeddings": False, "sliding_window": None,
            "max_position_embeddings": 32768,
        },
    },
    {
        "id": "qwen2.5-7b",
        "label": "Qwen2.5 7B",
        "hf_id": "Qwen/Qwen2.5-7B-Instruct",
        "published_params_billion": 7.61,
        "config": {
            "model_type": "qwen2", "num_hidden_layers": 28, "hidden_size": 3584,
            "intermediate_size": 18944, "num_attention_heads": 28, "num_key_value_heads": 4,
            "vocab_size": 152064, "tie_word_embeddings": False, "sliding_window": 131072,
            "use_sliding_window": False, "max_window_layers": 28,
            "max_position_embeddings": 32768,
        },
    },
    {
        "id": "llama-3.1-8b",
        "label": "Llama 3.1 8B",
        "hf_id": "meta-llama/Llama-3.1-8B-Instruct",
        "published_params_billion": 8.03,
        "config": {
            "model_type": "llama", "num_hidden_layers": 32, "hidden_size": 4096,
            "intermediate_size": 14336, "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 128, "vocab_size": 128256, "tie_word_embeddings": False,
            "max_position_embeddings": 131072,
        },
    },
    {
        "id": "qwen3-8b",
        "label": "Qwen3 8B",
        "hf_id": "Qwen/Qwen3-8B",
        "published_params_billion": 8.19,
        "config": {
            "model_type": "qwen3", "num_hidden_layers": 36, "hidden_size": 4096,
            "intermediate_size": 12288, "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 128, "vocab_size": 151936, "tie_word_embeddings": False,
            "sliding_window": None, "use_sliding_window": False,
            "max_position_embeddings": 40960,
        },
    },
    {
        "id": "gemma-2-9b",
        "label": "Gemma 2 9B",
        "hf_id": "google/gemma-2-9b-it",
        "published_params_billion": 9.24,
        "config": {
            "model_type": "gemma2", "num_hidden_layers": 42, "hidden_size": 3584,
            "intermediate_size": 14336, "num_attention_heads": 16, "num_key_value_heads": 8,
            "head_dim": 256, "vocab_size": 256000, "tie_word_embeddings": True,
            "sliding_window": 4096, "max_position_embeddings": 8192,
        },
    },
    {
        "id": "gemma-3-12b",
        "label": "Gemma 3 12B (texto)",
        "hf_id": "google/gemma-3-12b-it",
        "published_params_billion": None,
        "config": {
            "model_type": "gemma3", "num_hidden_layers": 48, "hidden_size": 3840,
            "intermediate_size": 15360, "num_attention_heads": 16, "num_key_value_heads": 8,
            "head_dim": 256, "vocab_size": 262208, "tie_word_embeddings": True,
            "sliding_window": 1024, "sliding_window_pattern": 6,
            "max_position_embeddings": 131072,
        },
    },
    {
        "id": "deepseek-v2-lite",
        "label": "DeepSeek-V2-Lite 16B (MoE, MLA)",
        "hf_id": "deepseek-ai/DeepSeek-V2-Lite-Chat",
        "published_params_billion": 15.7,
        "config": {
            "model_type": "deepseek_v2", "num_hidden_layers": 27, "hidden_size": 2048,
            "intermediate_size": 10944, "moe_intermediate_size": 1408,
            "num_attention_heads": 16, "num_key_value_heads": 16,
            "kv_lora_rank": 512, "q_lora_rank": None, "qk_rope_head_dim": 64,
            "qk_nope_head_dim": 128, "v_head_dim": 128, "n_routed_experts": 64,
            "n_shared_experts": 2, "first_k_dense_replace": 1, "moe_layer_freq": 1,
            "vocab_size": 102400, "tie_word_embeddings": False,
            "max_position_embeddings": 163840,
        },
    },
]

_BY_ID = {entry["id"]: entry for entry in CATALOG}


def catalog_entry(model_id: str) -> dict[str, Any]:
    try:
        return _BY_ID[model_id]
    except KeyError as exc:
        raise KeyError(f"modelo {model_id!r} no está en el catálogo") from exc


def catalog_spec(model_id: str) -> ModelSpec:
    entry = catalog_entry(model_id)
    return spec_from_hf_config(entry["config"], name=entry["label"])


@lru_cache(maxsize=1)
def catalog_provenance() -> dict[str, dict[str, Any]]:
    path = Path(__file__).resolve().parents[4] / "models" / "manifest.json"
    if not path.is_file():
        return {}
    return {row["id"]: {key: row.get(key) for key in ("status", "source", "revision", "license", "sha256", "http_status")}
            for row in json.loads(path.read_text(encoding="utf-8"))}
