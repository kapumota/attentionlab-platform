"""Coherencia de versión y reglas documentales de la rc4."""

import re
from pathlib import Path

from app.version import APP_VERSION

ROOT = Path(__file__).resolve().parents[3]


def test_core_package_version_matches_app_version():
    pyproject = (ROOT / "apps/api/pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version = "(.+)"$', pyproject, re.M).group(1)
    assert version == APP_VERSION.replace("-", "")


def test_development_rules_points_to_core_package():
    text = (ROOT / "docs/REGLAS_DESARROLLO.md").read_text(encoding="utf-8")
    assert "apps/api/attentionlab_core/" in text


def test_release_notes_keep_publication_checklist():
    text = (ROOT / "RELEASE_NOTES.md").read_text(encoding="utf-8")
    assert APP_VERSION in text
    for item in ("Docker", "Sync to Hugging Face Space", "vLLM", "NVML", "acceso restringido"):
        assert item in text, item
