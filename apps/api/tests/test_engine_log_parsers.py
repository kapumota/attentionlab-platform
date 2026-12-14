"""Los parsers del arnés L2 reconocen los formatos de log documentados."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "validation" / "engines"))

from parse_logs import parse_llamacpp, parse_vllm  # noqa: E402

VLLM_LOG = """
INFO 12-08 10:00:01 [gpu_model_runner.py:1595] Model loading took 5.9845 GiB and 3.12 seconds
INFO 12-08 10:00:09 [gpu_worker.py:227] Available KV cache memory: 6.42 GiB
INFO 12-08 10:00:09 [kv_cache_utils.py:716] GPU KV cache size: 60,096 tokens
INFO 12-08 10:00:09 [kv_cache_utils.py:720] Maximum concurrency for 32,768 tokens per request: 1.83x
"""

LLAMA_LOG = (
    "llama_kv_cache_unified: size = 1904.00 MiB ( 32768 cells,  28 layers,  1/1 seqs), "
    "K (q8_0):  952.00 MiB, V (q8_0):  952.00 MiB\n"
    "llama_kv_cache:       CUDA0 KV buffer size =   512.00 MiB\n"
    "llama_kv_cache: size =  128.00 MiB (  1024 cells,  40 layers,  1/1 seqs), K (f16):   64.00 MiB, V (f16):   64.00 MiB\n"
)


def test_parse_vllm():
    rep = parse_vllm(VLLM_LOG)
    assert rep.weights_gib == 5.9845
    assert rep.available_kv_gib == 6.42
    assert rep.kv_cache_tokens == 60096
    assert rep.concurrency_context == 32768
    assert rep.max_concurrency == 1.83


def test_parse_llamacpp_two_caches():
    reps = parse_llamacpp(LLAMA_LOG)
    assert len(reps) == 2
    assert (reps[0].cells, reps[0].layers, reps[0].k_type) == (32768, 28, "q8_0")
    assert reps[1].kv_mib == 128.0


def test_llamacpp_q8_accounting_matches_l0(tmp_path):
    import argparse

    from compare import compare_llamacpp

    log = tmp_path / "llama.log"
    log.write_text(LLAMA_LOG.splitlines()[0] + "\n", encoding="utf-8")
    args = argparse.Namespace(model="llama-3.2-3b", log=str(log), kv_dtype="q8_0", context=32768, threshold=0.0)
    (row,) = compare_llamacpp(args)
    assert row["predicho_L0"] == row["reportado_L2"] == 1904.0
    assert row["estado"] == "ok"
