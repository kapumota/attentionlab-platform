"""Inventario CycloneDX de los componentes declarados para distribuir y construir V3."""
import json
import re
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
components = {}


def add(name, version, **fields):
    key = (fields.get("purl", name), version)
    components[key] = dict(type="library", name=name, version=version) | fields


for lock in sorted((ROOT / "apps/api").glob("requirements*.lock")):
    for name, version in re.findall(r"^([\w.-]+)(?:\[[^\]]+\])?==([^ ;\\\n]+)", lock.read_text(), re.M):
        add(name, version, purl=f"pkg:pypi/{name}@{version}")
for path, entry in json.loads((ROOT / "apps/web/package-lock.json").read_text())["packages"].items():
    if path:
        name = path.split("node_modules/")[-1]
        version = entry["version"]
        add(name, version, purl=f"pkg:npm/{quote(name)}@{version}")
for name, tag, digest in re.findall(r"^FROM ([^:]+):([^@]+)@sha256:([0-9a-f]{64}) ", (ROOT / "Dockerfile").read_text(), re.M):
    add(name, tag, type="container", hashes=[dict(alg="SHA-256", content=digest)])
print(json.dumps(dict(bomFormat="CycloneDX", specVersion="1.5", version=1,
                      components=list(components.values())), indent=2))
