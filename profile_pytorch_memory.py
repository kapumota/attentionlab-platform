#!/usr/bin/env python3
"""Entrada compatible al perfil CPU histórico; no sobrescribe datos por defecto."""
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    args = sys.argv[1:]
    if not any(arg == "--output" or arg.startswith("--output=") for arg in args):
        sys.argv.extend(["--output", str(root / "validation/results/pytorch_memory_profile.csv")])
    runpy.run_path(str(root / "paper/profile_pytorch_memory.py"), run_name="__main__")
