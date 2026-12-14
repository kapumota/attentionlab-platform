"""Planificador de capacidad de inferencia: pesos + KV cache frente a VRAM.

Responde tres preguntas sobre un modelo real descrito por su ``config.json``:

1. ``fit``: con contexto ``T`` y ``N`` secuencias simultáneas, ¿cabe en la GPU?
2. ``max_context``: con ``N`` secuencias, ¿cuál es el contexto máximo?
3. ``max_concurrency``: con contexto ``T``, ¿cuántas secuencias caben?

Convenciones (todas explícitas en la salida):

* Unidades binarias (GiB = 2**30 bytes), que son las que reportan
  ``nvidia-smi``, PyTorch y vLLM. El artículo de dimensionamiento lógico usa GB
  decimales; ambos coexisten y no deben mezclarse.
* Toda magnitud lleva ``validation_level``. Este módulo solo produce L0
  (contabilidad analítica exacta). L1 a L3 se agregan desde ``validation/``.
* Lo no modelado se declara en ``not_modeled`` en lugar de inventar una
  constante: activaciones pico, CUDA graphs, workspace de kernels,
  fragmentación y contexto CUDA.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from fractions import Fraction

from .model_spec import ModelSpec

GIB = 2**30

# Bytes por elemento de KV cache, incluida la sobrecarga de escalas por bloque.
# q8_0 y q4_0 siguen el formato GGML de llama.cpp: bloques de 32 valores con
# una escala fp16 (34 y 18 bytes por bloque respectivamente).
KV_DTYPE_BYTES: dict[str, Fraction] = {
    "fp32": Fraction(4),
    "fp16": Fraction(2),
    "bf16": Fraction(2),
    "fp8": Fraction(1),
    "q8_0": Fraction(34, 32),
    "q4_0": Fraction(18, 32),
}

# Bytes por parámetro de las proyecciones lineales de los bloques. int4_g128
# corresponde a AWQ/GPTQ con grupos de 128: 4 bits por peso, escala fp16 y
# punto cero de 4 bits por grupo. Embeddings, lm_head y normas se mantienen
# en 16 bits en esos formatos.
WEIGHT_DTYPE_BYTES: dict[str, Fraction] = {
    "fp32": Fraction(4),
    "bf16": Fraction(2),
    "fp16": Fraction(2),
    "fp8": Fraction(1),
    "int8": Fraction(1),
    "int4_g128": Fraction(1, 2) + Fraction(2, 128) + Fraction(1, 2 * 128),
}

NOT_MODELED = (
    "activaciones pico durante prefill",
    "CUDA graphs y workspace de kernels (cuBLAS, FlashAttention)",
    "contexto CUDA y memoria del driver",
    "fragmentación del asignador",
    "torre de visión en modelos multimodales",
)


@dataclass(frozen=True)
class GpuPreset:
    id: str
    label: str
    vram_gib: float


GPU_PRESETS: tuple[GpuPreset, ...] = (
    GpuPreset("rtx-4060-ti-16", "RTX 4060 Ti 16 GB (nominal)", 16),
    GpuPreset("rtx-4080-super", "RTX 4080 SUPER 16 GB (nominal)", 16),
    GpuPreset("rtx-3090", "RTX 3090 24 GB (nominal)", 24),
    GpuPreset("rtx-4090", "RTX 4090 24 GB (nominal)", 24),
    GpuPreset("l4", "NVIDIA L4 24 GB (nominal)", 24),
    GpuPreset("a100-40", "A100 40 GB (nominal)", 40),
    GpuPreset("l40s", "L40S 48 GB (nominal)", 48),
    GpuPreset("a100-80", "A100 80 GB (nominal)", 80),
    GpuPreset("h100-80", "H100 80 GB (nominal)", 80),
)


@dataclass(frozen=True)
class CapacityQuery:
    context_length: int
    concurrency: int = 1
    vram_gib: float = 16.0
    weight_dtype: str = "bf16"
    kv_dtype: str = "bf16"
    gpu_memory_utilization: float = 0.90
    """Fracción de VRAM que el motor puede usar (por defecto de vLLM: 0.90)."""
    runtime_reserve_gib: float = 0.0
    """Reserva declarada por el usuario para lo no modelado. 0 = sin reserva."""
    block_size: int = 16
    """Granularidad de páginas de KV (vLLM usa 16 tokens). 1 = sin paginación."""

    def validate(self) -> None:
        if type(self.context_length) is not int or not 1 <= self.context_length <= 16777216:
            raise ValueError("context_length debe ser >= 1")
        if type(self.concurrency) is not int or not 1 <= self.concurrency <= 4096:
            raise ValueError("concurrency debe ser >= 1")
        if type(self.vram_gib) not in (int, float) or not (0 < self.vram_gib <= 4096):
            raise ValueError("vram_gib fuera de rango")
        if type(self.gpu_memory_utilization) not in (int, float) or not (0 < self.gpu_memory_utilization <= 1):
            raise ValueError("gpu_memory_utilization debe estar en (0, 1]")
        if type(self.runtime_reserve_gib) not in (int, float) or not 0 <= self.runtime_reserve_gib <= 4096:
            raise ValueError("runtime_reserve_gib no puede ser negativo")
        if type(self.block_size) is not int or not 1 <= self.block_size <= 1024:
            raise ValueError("block_size debe ser >= 1")
        if not isinstance(self.weight_dtype, str) or self.weight_dtype not in WEIGHT_DTYPE_BYTES:
            raise ValueError(f"weight_dtype no soportado: {self.weight_dtype}")
        if not isinstance(self.kv_dtype, str) or self.kv_dtype not in KV_DTYPE_BYTES:
            raise ValueError(f"kv_dtype no soportado: {self.kv_dtype}")


def _ceil_to(value: int, block: int) -> int:
    return -(-value // block) * block


def weight_bytes(spec: ModelSpec, weight_dtype: str) -> Fraction:
    p = spec.params
    linear = WEIGHT_DTYPE_BYTES[weight_dtype]
    if weight_dtype in {"int4_g128", "int8", "fp8"}:
        rest = Fraction(2)  # embeddings, lm_head y normas quedan en 16 bits
    else:
        rest = linear
    return linear * p.linear_in_blocks + rest * (p.embedding + p.lm_head + p.norms + p.other)


def kv_tokens_per_layer(layer_kind: str, window: int | None, context_length: int, block_size: int) -> int:
    """Tokens que una capa mantiene en cache para una secuencia de longitud T."""
    if layer_kind == "sliding" and window is not None:
        held = min(context_length, window)
    else:
        held = context_length
    return _ceil_to(held, block_size)


def kv_bytes_per_sequence(spec: ModelSpec, context_length: int, kv_dtype: str, block_size: int = 1) -> Fraction:
    per_value = KV_DTYPE_BYTES[kv_dtype]
    total = 0
    for layer in spec.layers:
        tokens = kv_tokens_per_layer(layer.kind, layer.window, context_length, block_size)
        total += tokens * layer.cached_values_per_token
    return per_value * total


def kv_bytes_per_token_full(spec: ModelSpec, kv_dtype: str) -> Fraction:
    """Bytes por token sumando todas las capas, sin recorte por ventana."""
    return KV_DTYPE_BYTES[kv_dtype] * sum(layer.cached_values_per_token for layer in spec.layers)


@dataclass
class Quantity:
    value: float
    unit: str
    validation_level: str = "L0"
    source: str = "estimación analítica bajo supuestos declarados"


@dataclass
class CapacityResult:
    model: str
    fits: bool
    status: str
    memory_fits: bool
    declared_context_limit: int | None
    max_context_memory_only: int
    usable_gib: Quantity
    weights_gib: Quantity
    kv_gib: Quantity
    reserve_gib: Quantity
    free_gib: Quantity
    kv_bytes_per_token: Quantity
    mha_equivalent_kv_gib: Quantity
    kv_reduction_vs_mha: float
    max_context_at_concurrency: int
    max_concurrency_at_context: int
    total_params_billion: float
    layer_summary: dict[str, int]
    verdict: str
    assumptions: list[str] = field(default_factory=list)
    not_modeled: list[str] = field(default_factory=lambda: list(NOT_MODELED))
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _kv_budget_bytes(spec: ModelSpec, q: CapacityQuery) -> Fraction:
    usable = Fraction(str(q.vram_gib)) * GIB * Fraction(str(q.gpu_memory_utilization))
    return usable - weight_bytes(spec, q.weight_dtype) - Fraction(str(q.runtime_reserve_gib)) * GIB


def max_context(spec: ModelSpec, q: CapacityQuery, upper: int = 1 << 24) -> int:
    """Mayor T tal que N secuencias de longitud T caben en el presupuesto de KV."""
    if type(upper) is not int or upper < 1:
        raise ValueError("upper debe ser un entero positivo")
    budget = _kv_budget_bytes(spec, q)
    if budget <= 0:
        return 0

    def fits(t: int) -> bool:
        return q.concurrency * kv_bytes_per_sequence(spec, t, q.kv_dtype, q.block_size) <= budget

    if not fits(1):
        return 0
    if fits(upper):
        return upper
    lo, hi = 1, upper
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid
    return lo


def max_concurrency(spec: ModelSpec, q: CapacityQuery) -> int:
    budget = _kv_budget_bytes(spec, q)
    per_seq = kv_bytes_per_sequence(spec, q.context_length, q.kv_dtype, q.block_size)
    if budget <= 0 or per_seq <= 0:
        return 0
    return math.floor(budget / per_seq)


def _fmt_ctx(t: int) -> str:
    if t >= 1024 and t % 1024 == 0:
        return f"{t // 1024}k"
    return f"{t:,}".replace(",", " ")


def plan(spec: ModelSpec, q: CapacityQuery) -> CapacityResult:
    q.validate()
    usable = Fraction(str(q.vram_gib)) * GIB * Fraction(str(q.gpu_memory_utilization))
    w = weight_bytes(spec, q.weight_dtype)
    kv = q.concurrency * kv_bytes_per_sequence(spec, q.context_length, q.kv_dtype, q.block_size)
    reserve = Fraction(str(q.runtime_reserve_gib)) * GIB
    free = usable - w - kv - reserve
    memory_fits = free >= 0
    context_ok = spec.max_position_embeddings is not None and q.context_length <= spec.max_position_embeddings
    fits = memory_fits and context_ok
    status = "UNSUPPORTED_CONFIGURATION" if not context_ok else ("FEASIBLE_L0_CONDITIONAL" if memory_fits else "INFEASIBLE_L0")

    mha_kv = (
        q.concurrency
        * KV_DTYPE_BYTES[q.kv_dtype]
        * _ceil_to(q.context_length, q.block_size)
        * spec.mha_equivalent_values_per_token
    )
    reduction = float(1 - kv / mha_kv) if mha_kv else 0.0

    memory_max = max_context(spec, q)
    t_max = min(memory_max, spec.max_position_embeddings) if spec.max_position_embeddings is not None else 0
    n_max = max_concurrency(spec, q) if context_ok else 0

    kinds: dict[str, int] = {}
    for layer in spec.layers:
        kinds[layer.kind] = kinds.get(layer.kind, 0) + 1

    ctx = _fmt_ctx(q.context_length)

    def seqs(n: int) -> str:
        return "1 secuencia" if n == 1 else f"{n} secuencias"

    if spec.max_position_embeddings is None:
        verdict = "Sin veredicto: el config.json no declara max_position_embeddings."
    elif not context_ok:
        verdict = (
            f"Fuera de contexto: el modelo declara {_fmt_ctx(spec.max_position_embeddings)} tokens "
            f"y se pidieron {ctx}. No se infieren extensiones RoPE/YaRN no modeladas."
        )
    elif w > usable - reserve:
        verdict = (
            f"No cabe: solo los pesos ({float(w) / GIB:.2f} GiB) superan la memoria utilizable "
            f"({float(usable - reserve) / GIB:.2f} GiB)."
        )
    elif fits:
        verb = "usa" if q.concurrency == 1 else "usan"
        verdict = (
            f"Compatible solo en L0 (ejecución física no confirmada): {seqs(q.concurrency)} de {ctx} tokens {verb} "
            f"{float(kv) / GIB:.2f} GiB de KV y quedan {float(free) / GIB:.2f} GiB. "
            f"Cota lógica: hasta {seqs(n_max)}. "
            + ("Reserva cero: margen del motor sin cuantificar." if q.runtime_reserve_gib == 0 else "Reserva declarada, no calibrada por esta herramienta.")
        )
    else:
        alt = f"caben hasta {seqs(n_max)} de {ctx}" if n_max else f"no cabe ninguna secuencia de {ctx}"
        verdict = (
            f"No cabe: faltan {float(-free) / GIB:.2f} GiB. Con esta GPU {alt}; "
            f"{seqs(q.concurrency)} {'cabría' if q.concurrency == 1 else 'cabrían'} con hasta {_fmt_ctx(t_max) if t_max else 0} tokens."
        )

    if any(note.startswith("Alcance textual:") for note in spec.notes):
        verdict += " Alcance textual; no confirma el checkpoint multimodal completo."

    assumptions = [
        f"VRAM de entrada {q.vram_gib} GiB x utilización {q.gpu_memory_utilization} (presupuesto declarado, no medición)",
        f"pesos en {q.weight_dtype}, KV en {q.kv_dtype}",
        f"páginas de {q.block_size} tokens por secuencia y capa",
        "capas sliding guardan min(T, W) tokens",
        f"reserva de runtime declarada: {q.runtime_reserve_gib} GiB",
    ]

    def gib(x: Fraction) -> Quantity:
        return Quantity(round(float(x) / GIB, 4), "GiB")

    return CapacityResult(
        model=spec.name,
        fits=fits,
        status=status,
        memory_fits=memory_fits,
        declared_context_limit=spec.max_position_embeddings,
        max_context_memory_only=memory_max,
        usable_gib=gib(usable),
        weights_gib=gib(w),
        kv_gib=gib(kv),
        reserve_gib=Quantity(q.runtime_reserve_gib, "GiB", "supuesto", "declarado por el usuario"),
        free_gib=gib(free),
        kv_bytes_per_token=Quantity(float(kv_bytes_per_token_full(spec, q.kv_dtype)), "B/token"),
        mha_equivalent_kv_gib=gib(mha_kv),
        kv_reduction_vs_mha=round(reduction, 6),
        max_context_at_concurrency=t_max,
        max_concurrency_at_context=n_max,
        total_params_billion=round(spec.params.total / 1e9, 4),
        layer_summary=kinds,
        verdict=verdict,
        assumptions=assumptions,
        notes=list(spec.notes),
    )
