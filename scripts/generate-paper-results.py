#!/usr/bin/env python3
"""Entrada portátil del generador histórico, sin configurar PYTHONPATH."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "apps/api"))
    runpy.run_path(str(ROOT / "scripts/generate-paper-kv-results.py"), run_name="__main__")
