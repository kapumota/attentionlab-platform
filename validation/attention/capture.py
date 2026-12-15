#!/usr/bin/env python3
"""Captura probabilidades post-softmax de un checkpoint Qwen local y verificado."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DIGESTS = {
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
}
PROMPTS = ["La memoria KV crece con el contexto.", "El gato duerme sobre la silla."]

def verify_snapshot(source: Path) -> None:
    # Only these four files may influence model/tokenizer loading.
    if {path.name for path in source.iterdir()} != set(DIGESTS):
        raise ValueError("la carpeta debe contener exactamente los cuatro archivos fijados")
    for filename, expected in DIGESTS.items():
        with (source / filename).open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 distinto de la revisión fijada: {filename}")


def capture(source: Path, prompts: list[str] | None = None) -> dict:
    verify_snapshot(source)
    import tokenizers
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        source, local_files_only=True, use_safetensors=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="eager",
    ).eval()
    examples = []
    with torch.inference_mode():
        for prompt in prompts or PROMPTS:
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            ids = inputs.input_ids[0].tolist()
            result = model(**inputs, use_cache=False, output_attentions=True, logits_to_keep=1)
            expected = (1, 14, len(ids), len(ids))
            if len(result.attentions) != 24 or any(tuple(item.shape) != expected for item in result.attentions):
                raise ValueError("geometría inesperada del tensor de atención")
            examples.append({
                "prompt": prompt,
                "tokens": [{"id": token, "piece": piece} for token, piece in
                           zip(ids, tokenizer.convert_ids_to_tokens(ids), strict=True)],
                "layers": [item[0].tolist() for item in result.attentions],
            })
    return {
        "schema": 1, "model": MODEL, "revision": REVISION, "license": "Apache-2.0",
        "sha256": DIGESTS, "runtime": {
            "python": platform.python_version(), "transformers": transformers.__version__,
            "torch": torch.__version__, "tokenizers": tokenizers.__version__, "device": "CPU",
            "dtype": "float32", "attention": "eager", "use_cache": False, "threads": 2,
        },
        "examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompts-file", type=Path,
                        help="una frase por línea; por defecto, las dos frases del fixture distribuido")
    args = parser.parse_args()
    prompts = None
    if args.prompts_file:
        prompts = [line.strip() for line in args.prompts_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not 1 <= len(prompts) <= 12 or any(len(p) > 200 for p in prompts):
            raise SystemExit("entre 1 y 12 frases de hasta 200 caracteres")
    data = capture(args.snapshot, prompts)
    args.output.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    print(f"{len(data['examples'])} capturas · 24 capas · 14 cabeceras Q · "
          f"SHA-256 {hashlib.sha256(args.output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
