"""Reglas de la rc5: superficie pública mínima, dependencias fijadas y sin restos de la 1.x."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
API = ROOT / "apps" / "api"


def _pins(path: Path) -> dict[str, str]:
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-\[\]]+)==([^\s;\\]+)", line)
        if m:
            pins[re.sub(r"\[.*\]", "", m.group(1)).lower().replace("_", "-")] = m.group(2)
    return pins


def test_locks_contain_every_direct_pin_with_hashes():
    for direct, lock in (("requirements.txt", "requirements.lock"), ("requirements-dev.txt", "requirements-dev.lock")):
        text = (API / lock).read_text(encoding="utf-8")
        locked = _pins(API / lock)
        wanted = _pins(API / direct)
        if direct == "requirements-dev.txt":
            wanted |= _pins(API / "requirements.txt")
        for name, version in wanted.items():
            assert locked.get(name) == version, (lock, name)
        blocks = re.split(r"\n(?=[a-z])", text.strip())
        assert all("--hash=sha256:" in b for b in blocks if "==" in b), lock


def test_docker_and_ci_install_with_hashes():
    assert "--require-hashes" in (ROOT / "Dockerfile").read_text(encoding="utf-8")
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "requirements-dev.lock" in ci and ci.count("--require-hashes") >= 2


def test_no_legacy_modules_remain():
    for name in ("rag", "mllm", "agents", "agent_debugger", "experiments", "real_models", "attention", "architecture", "learning"):
        assert not (API / "app" / "routers" / f"{name}.py").exists(), name
    assert not (ROOT / "apps" / "web" / "legacy").exists()
    for path in list((API / "app").rglob("*.py")) + list((ROOT / "apps/web/src").rglob("*.ts*")):
        text = path.read_text(encoding="utf-8")
        assert "ENABLE_LEGACY" not in text and "Math.random" not in text, path


def test_engine_versions_are_pinned():
    assert "vllm==0.11.2" in (ROOT / "validation/requirements-vllm.txt").read_text(encoding="utf-8")
    assert "b7200" in (ROOT / "validation/MOTORES.md").read_text(encoding="utf-8")
