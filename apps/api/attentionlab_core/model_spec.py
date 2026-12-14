"""Especificación de modelo derivada de un ``config.json`` de Hugging Face.

Este módulo es la fuente canónica para traducir hiperparámetros publicados
por un modelo real a las magnitudes que usa el planificador de capacidad:
tipo de cada capa (atención completa, ventana deslizante o MLA), elementos
cacheados por token y por capa, y número de parámetros.

Todas las cantidades son exactas respecto del ``config.json`` (nivel L0 de
validación). No se usan constantes empíricas ni proxies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

LayerKind = Literal["full", "sliding", "mla"]

SUPPORTED_MODEL_TYPES = (
    "llama",
    "mistral",
    "qwen2",
    "qwen3",
    "gemma2",
    "gemma3",
    "gemma3_text",
    "deepseek_v2",
    "deepseek_v3",
)


class UnsupportedConfigError(ValueError):
    """El ``config.json`` no pertenece a una familia soportada o está incompleto."""


@dataclass(frozen=True)
class LayerSpec:
    kind: LayerKind
    window: int | None
    cached_values_per_token: int
    """Elementos (no bytes) que la capa guarda por token en la KV cache."""


@dataclass(frozen=True)
class ParamBreakdown:
    embedding: int
    lm_head: int
    attention: int
    mlp: int
    norms: int
    other: int = 0

    @property
    def total(self) -> int:
        return self.embedding + self.lm_head + self.attention + self.mlp + self.norms + self.other

    @property
    def linear_in_blocks(self) -> int:
        """Parámetros de proyecciones lineales dentro de los bloques (cuantizables)."""
        return self.attention + self.mlp


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_type: str
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    layers: tuple[LayerSpec, ...]
    params: ParamBreakdown
    max_position_embeddings: int | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    # Dimensiones explícitas para la referencia MHA hipotética de MLA.
    mha_values_per_layer: int | None = None

    @property
    def is_mla(self) -> bool:
        return any(layer.kind == "mla" for layer in self.layers)

    @property
    def mha_equivalent_values_per_token(self) -> int:
        """Elementos por token de una referencia MHA con las mismas capas y heads."""
        return self.num_layers * (self.mha_values_per_layer if self.mha_values_per_layer is not None
                                  else 2 * self.num_attention_heads * self.head_dim)


# Solo enteros JSON; evita conversiones silenciosas y tamaños abusivos.
def _validate_config(cfg: Mapping[str, Any], model_type: str) -> None:
    nonnegative = {"max_window_layers", "first_k_dense_replace", "n_shared_experts"}
    bounds = {"num_hidden_layers": 512, "max_position_embeddings": 16777216,
              "vocab_size": 2000000, "num_attention_heads": 512,
              "num_key_value_heads": 512, "head_dim": 4096,
              "sliding_window": 16777216, "n_routed_experts": 1024,
              "n_shared_experts": 1024}
    keys = set(bounds) | nonnegative | {"hidden_size", "intermediate_size", "kv_lora_rank", "q_lora_rank",
        "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim", "moe_intermediate_size", "moe_layer_freq", "sliding_window_pattern"}
    for key in keys:
        value = cfg.get(key)
        if value is None:
            continue
        if type(value) not in (int, float) or not (0 if key in nonnegative else 1) <= value <= bounds.get(key, 262144) or int(value) != value:
            raise UnsupportedConfigError(f"{key}: entero fuera de rango o tipo inválido")
    for key in ("tie_word_embeddings", "attention_bias", "use_sliding_window", "mlp_bias"):
        if key in cfg and type(cfg[key]) is not bool:
            raise UnsupportedConfigError(f"{key}: se requiere booleano")
    if cfg.get("mlp_bias") or (cfg.get("attention_bias") and model_type != "qwen2"):
        raise UnsupportedConfigError("bias de proyecciones no modelado para esta familia")
    if cfg.get("layer_types") is not None:
        lt = cfg["layer_types"]
        if not isinstance(lt, list) or len(lt) != cfg.get("num_hidden_layers") or any(x not in ("full_attention", "sliding_attention") for x in lt):
            raise UnsupportedConfigError("layer_types inválido o arquitectura no soportada")
        if model_type.startswith("deepseek"):
            raise UnsupportedConfigError("layer_types explícito no modelado para MLA")
        if "sliding_attention" in lt and not cfg.get("sliding_window"):
            raise UnsupportedConfigError("falta sliding_window")
    if cfg.get("use_sliding_window") and not cfg.get("sliding_window"):
        raise UnsupportedConfigError("falta sliding_window")
    if cfg.get("use_sliding_window") and cfg.get("max_window_layers", 0) is not None and cfg.get("max_window_layers", 0) > (cfg.get("num_hidden_layers") or 0):
        raise UnsupportedConfigError("max_window_layers supera número de capas")
    if cfg.get("first_k_dense_replace", 0) is not None and cfg.get("first_k_dense_replace", 0) > (cfg.get("num_hidden_layers") or 0):
        raise UnsupportedConfigError("first_k_dense_replace supera número de capas")


def _require(cfg: Mapping[str, Any], key: str) -> Any:
    value = cfg.get(key)
    if value is None:
        raise UnsupportedConfigError(f"falta el campo obligatorio {key!r} en config.json")
    return value


def _text_config(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    """Los modelos multimodales (Gemma 3) anidan la parte de texto."""
    if "text_config" in cfg:
        text = cfg["text_config"]
        if (cfg.get("model_type") != "gemma3" or not isinstance(text, Mapping)
                or text.get("model_type", "gemma3_text") not in ("gemma3", "gemma3_text")):
            raise UnsupportedConfigError("solo se admite text_config de Gemma 3")
        return {**text, "model_type": "gemma3"}
    return cfg


def _layer_kinds(cfg: Mapping[str, Any], model_type: str, num_layers: int) -> list[tuple[LayerKind, int | None]]:
    if model_type in {"deepseek_v2", "deepseek_v3"}:
        return [("mla", None)] * num_layers

    window = cfg.get("sliding_window")
    layer_types = cfg.get("layer_types")
    if isinstance(layer_types, list) and len(layer_types) == num_layers:
        kinds: list[tuple[LayerKind, int | None]] = []
        for item in layer_types:
            if item == "sliding_attention":
                if not window:
                    raise UnsupportedConfigError("layer_types declara capas sliding sin sliding_window")
                kinds.append(("sliding", int(window)))
            else:
                kinds.append(("full", None))
        return kinds

    if model_type == "gemma2":
        # transformers: is_sliding = not bool(layer_idx % 2)
        w = int(_require(cfg, "sliding_window"))
        return [("sliding", w) if i % 2 == 0 else ("full", None) for i in range(num_layers)]

    if model_type in {"gemma3", "gemma3_text"}:
        # transformers: is_sliding = bool((layer_idx + 1) % sliding_window_pattern)
        w = int(_require(cfg, "sliding_window"))
        pattern = int(cfg.get("sliding_window_pattern") or 6)
        return [("sliding", w) if (i + 1) % pattern else ("full", None) for i in range(num_layers)]

    if model_type in {"qwen2", "qwen3"}:
        # Qwen publica sliding_window pero lo desactiva con use_sliding_window=false.
        if cfg.get("use_sliding_window") and window:
            max_window_layers = int(cfg["max_window_layers"] if cfg.get("max_window_layers") is not None else num_layers)
            return [("sliding", int(window)) if i >= max_window_layers else ("full", None) for i in range(num_layers)]
        return [("full", None)] * num_layers

    if window:
        return [("sliding", int(window))] * num_layers
    return [("full", None)] * num_layers


def _dense_params(cfg: Mapping[str, Any], model_type: str, h: int, nh: int, nkv: int, hd: int, n_layers: int) -> ParamBreakdown:
    inter = int(_require(cfg, "intermediate_size"))
    vocab = int(_require(cfg, "vocab_size"))
    tied = bool(cfg.get("tie_word_embeddings", model_type.startswith("gemma")))

    q = h * nh * hd
    kv = 2 * h * nkv * hd
    o = nh * hd * h
    bias = (nh * hd + 2 * nkv * hd) if (model_type == "qwen2" or cfg.get("attention_bias")) else 0
    qk_norm = 2 * hd if model_type in {"qwen3", "gemma3", "gemma3_text"} else 0
    attn = n_layers * (q + kv + o)
    mlp = n_layers * 3 * h * inter
    norms_per_layer = 4 * h if model_type.startswith("gemma") else 2 * h
    norms = n_layers * (norms_per_layer + qk_norm) + h
    embedding = vocab * h
    lm_head = 0 if tied else vocab * h
    return ParamBreakdown(embedding=embedding, lm_head=lm_head, attention=attn, mlp=mlp, norms=norms, other=n_layers * bias)


def _deepseek_params(cfg: Mapping[str, Any], h: int, nh: int, n_layers: int) -> ParamBreakdown:
    vocab = int(_require(cfg, "vocab_size"))
    kv_rank = int(_require(cfg, "kv_lora_rank"))
    rope = int(_require(cfg, "qk_rope_head_dim"))
    nope = int(_require(cfg, "qk_nope_head_dim"))
    v_dim = int(_require(cfg, "v_head_dim"))
    q_rank = cfg.get("q_lora_rank")

    if q_rank:
        q = h * int(q_rank) + int(q_rank) * nh * (nope + rope)
    else:
        q = h * nh * (nope + rope)
    kv_a = h * (kv_rank + rope)
    kv_b = kv_rank * nh * (nope + v_dim)
    o = nh * v_dim * h
    attn = n_layers * (q + kv_a + kv_b + o)

    inter = int(_require(cfg, "intermediate_size"))
    moe_inter = int(_require(cfg, "moe_intermediate_size"))
    n_routed = int(_require(cfg, "n_routed_experts"))
    n_shared = int(cfg.get("n_shared_experts") or 0)
    first_dense = int(cfg.get("first_k_dense_replace") or 0)
    freq = int(cfg.get("moe_layer_freq") or 1)
    moe_layers = [i for i in range(n_layers) if i >= first_dense and i % freq == 0]
    dense_layers = n_layers - len(moe_layers)
    router_bias = n_routed if cfg.get("topk_method") == "noaux_tc" else 0
    per_moe = 3 * h * moe_inter * (n_routed + n_shared)
    mlp = dense_layers * 3 * h * inter + len(moe_layers) * per_moe

    norms = n_layers * (2 * h + kv_rank + (q_rank or 0)) + h
    tied = bool(cfg.get("tie_word_embeddings", False))
    return ParamBreakdown(
        embedding=vocab * h,
        lm_head=0 if tied else vocab * h,
        attention=attn,
        mlp=mlp,
        norms=norms,
        other=len(moe_layers) * (h * n_routed + router_bias),
    )


def spec_from_hf_config(cfg: Mapping[str, Any], name: str | None = None) -> ModelSpec:
    """Construye un :class:`ModelSpec` a partir de un ``config.json`` de HF."""
    if not isinstance(cfg, Mapping):
        raise UnsupportedConfigError("config.json debe ser un objeto")
    if "text_config" in cfg and not isinstance(cfg["text_config"], Mapping):
        raise UnsupportedConfigError("text_config debe ser un objeto")
    nested = "text_config" in cfg
    cfg = _text_config(cfg)
    model_type = cfg.get("model_type")
    if not isinstance(model_type, str) or model_type not in SUPPORTED_MODEL_TYPES:
        raise UnsupportedConfigError(
            f"model_type {model_type!r} no soportado; soportados: {', '.join(SUPPORTED_MODEL_TYPES)}"
        )

    if any(field in cfg for field in ("vision_config", "audio_config")):
        raise UnsupportedConfigError("configuración multimodal fuera del alcance del contador")
    architectures = cfg.get("architectures")
    expected_architecture = {
        "llama": "LlamaForCausalLM", "mistral": "MistralForCausalLM",
        "qwen2": "Qwen2ForCausalLM", "qwen3": "Qwen3ForCausalLM",
        "gemma2": "Gemma2ForCausalLM", "gemma3": "Gemma3ForCausalLM",
        "gemma3_text": "Gemma3ForCausalLM", "deepseek_v2": "DeepseekV2ForCausalLM",
        "deepseek_v3": "DeepseekV3ForCausalLM",
    }
    if architectures is not None and architectures != [expected_architecture[model_type]]:
        raise UnsupportedConfigError("architectures no soportado para la familia declarada")
    if model_type == "llama" and (cfg.get("sliding_window") or cfg.get("use_sliding_window")
            or "sliding_attention" in (cfg.get("layer_types") if isinstance(cfg.get("layer_types"), list) else [])):
        raise UnsupportedConfigError("ventana deslizante no soportada para llama")
    _validate_config(cfg, model_type)
    n_layers = int(_require(cfg, "num_hidden_layers"))
    h = int(_require(cfg, "hidden_size"))
    nh = int(_require(cfg, "num_attention_heads"))
    nkv = int(cfg.get("num_key_value_heads") or nh)
    if nkv > nh or nh % nkv != 0:
        raise UnsupportedConfigError(f"num_key_value_heads={nkv} debe dividir a num_attention_heads={nh}")
    if cfg.get("head_dim") is None and h % nh != 0:
        raise UnsupportedConfigError("hidden_size debe dividirse entre heads si no hay head_dim")
    hd = int(cfg.get("head_dim") or h // nh)
    if hd < 1:
        raise UnsupportedConfigError("head_dim inválido")
    notes: list[str] = []
    if nested or model_type in {"gemma3", "gemma3_text"}:
        notes.append("Alcance textual: no incluye torre de visión ni proyector multimodal; no confirma el checkpoint completo.")
    if cfg.get("rope_scaling") is not None:
        notes.append("RoPE scaling declarado: no se infiere una extensión adicional al límite de contexto publicado.")
    mha_values = 2 * nh * hd

    kinds = _layer_kinds(cfg, model_type, n_layers)
    layers: list[LayerSpec] = []
    if model_type in {"deepseek_v2", "deepseek_v3"}:
        kv_rank = int(_require(cfg, "kv_lora_rank"))
        rope = int(_require(cfg, "qk_rope_head_dim"))
        mha_values = nh * (int(_require(cfg, "qk_nope_head_dim")) + rope + int(_require(cfg, "v_head_dim")))
        per_layer = kv_rank + rope  # latente comprimido c_KV + clave RoPE desacoplada
        layers = [LayerSpec("mla", None, per_layer) for _ in range(n_layers)]
        params = _deepseek_params(cfg, h, nh, n_layers)
        notes.append(
            f"MLA: se cachea c_KV ({kv_rank}) y la clave RoPE ({rope}) por token y capa, sin factor 2."
        )
    else:
        per_layer = 2 * nkv * hd
        layers = [LayerSpec(kind, window, per_layer) for kind, window in kinds]
        params = _dense_params(cfg, model_type, h, nh, nkv, hd, n_layers)

    if any(layer.kind == "sliding" for layer in layers):
        n_sliding = sum(1 for layer in layers if layer.kind == "sliding")
        notes.append(f"{n_sliding} de {n_layers} capas usan ventana deslizante.")

    if params.total > 2**43:
        raise UnsupportedConfigError("número de parámetros excede rango numérico del planificador")
    return ModelSpec(
        name=name or str(cfg.get("_name_or_path") or model_type),
        model_type=model_type,
        num_layers=n_layers,
        hidden_size=h,
        num_attention_heads=nh,
        num_kv_heads=nkv,
        head_dim=hd,
        vocab_size=int(_require(cfg, "vocab_size")),
        layers=tuple(layers),
        params=params,
        max_position_embeddings=int(cfg["max_position_embeddings"]) if cfg.get("max_position_embeddings") is not None else None,
        notes=tuple(notes),
        mha_values_per_layer=mha_values,
    )
