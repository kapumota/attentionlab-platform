"""Coherencia de versiones y contratos documentales."""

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


def test_all_public_version_fields_agree():
    import json
    for path in ("package.json", "apps/web/package.json", "apps/web/package-lock.json"):
        content = json.loads((ROOT / path).read_text(encoding="utf-8"))
        assert content["version"] == APP_VERSION, path
        if path.endswith("package-lock.json"):
            assert content["packages"][""]["version"] == APP_VERSION
    assert f"image: attention-ai-lab:{APP_VERSION}" in (ROOT / "docker-compose.yml").read_text()
    assert '--no-proxy-headers' in (ROOT / "Dockerfile").read_text()
