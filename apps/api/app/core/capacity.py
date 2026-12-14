"""Compatibility imports for Attention AI Lab's historical internal paths."""
from attentionlab_core.capacity import (
    GIB, GPU_PRESETS, KV_DTYPE_BYTES, NOT_MODELED, WEIGHT_DTYPE_BYTES,
    CapacityQuery, CapacityResult, GpuPreset, Quantity, kv_bytes_per_sequence,
    kv_bytes_per_token_full, kv_tokens_per_layer, max_concurrency, max_context,
    plan, weight_bytes,
)
