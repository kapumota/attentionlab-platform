"""Adaptador de captura para vLLM 0.11.2, un único worker GPU."""
import json
import os
from pathlib import Path

from vllm.v1.worker.gpu_worker import Worker


def describe(config, version: str, parallel: int) -> dict:
    kinds = {"MLAAttentionSpec": "mla", "FullAttentionSpec": "full", "SlidingWindowSpec": "sliding"}
    groups = []
    for group in config.kv_cache_groups:
        spec = group.kv_cache_spec
        kind = kinds.get(type(spec).__name__)
        dtype = {"torch.float16": "fp16", "torch.bfloat16": "bf16", "torch.float32": "fp32",
                 "torch.float8_e4m3fn": "fp8"}.get(str(getattr(spec, "dtype", None)))
        if not kind or not dtype:
            raise ValueError("vLLM reportó un tipo de grupo o dtype sin adaptador")
        if kind == "full" and (spec.sliding_window or spec.attention_chunk_size):
            raise ValueError("vLLM colapsó un layout híbrido en un grupo full")
        groups.append({"layers": list(group.layer_names), "kind": kind, "dtype": dtype,
                       "window": getattr(spec, "sliding_window", None), "block_size": spec.block_size,
                       "page_bytes_per_layer": spec.page_size_bytes,
                       "layout_dtype": getattr(spec, "cache_dtype_str", None)})
    return {"schema": 1, "engine": "vllm", "version": version, "tensor_parallel": parallel,
            "num_blocks": config.num_blocks, "groups": groups,
            "allocation_plan": [{"bytes": proc.size, "shared_by": list(proc.shared_by)}
                                for proc in config.kv_cache_tensors]}


class AuditWorker(Worker):
    def initialize_from_config(self, kv_cache_config):
        import vllm
        version = vllm.__version__
        parallel = self.vllm_config.parallel_config.tensor_parallel_size
        if version != "0.11.2" or parallel != 1:
            raise RuntimeError("captura compatible únicamente con vLLM 0.11.2 y TP=1")
        report = describe(kv_cache_config, version, parallel)
        super().initialize_from_config(kv_cache_config)
        path = Path(os.environ["ATTENTIONLAB_KV_LAYOUT"])
        with path.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2)
