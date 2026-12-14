"""El catálogo del frontend debe estar regenerado desde Python."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def test_frontend_catalog_in_sync():
    spec = importlib.util.spec_from_file_location("export_catalog", ROOT / "scripts" / "export-model-catalog.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for path, text in module.render().items():
        assert path.read_text(encoding="utf-8") == text, f"{path.name} desactualizado: ejecute scripts/export-model-catalog.py"
