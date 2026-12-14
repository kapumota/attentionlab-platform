#!/usr/bin/env python3
"""Comprueba hashes históricos y opcionalmente los contrasta con el ZIP RC1."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
PROTECTED = ("paper/", "data/", "docs/paper-revision-2026/")
REPRODUCTION = {
    "scripts/reproduce-paper.sh", "scripts/verify-paper-reproduction.py",
    "scripts/generate-paper-kv-results.py", "scripts/generate-kv-cache-validation-report.py",
    "scripts/run-reproducibility-capsule.sh", ".github/workflows/reproducibility.yml",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rc1-zip", type=Path)
    args = parser.parse_args()
    prior = json.loads((ROOT / "docs" / "auditoria" / "AUDIT_PRESERVATION.json").read_text())
    manifest = json.loads((ROOT / "docs" / "auditoria" / "PRESERVATION_V3.json").read_text())
    entries = manifest["files"]
    assert set(prior) <= set(entries)
    for file, digest in entries.items():
        archived = {".github/workflows/reproducibility.yml": "docs/auditoria/historico/reproducibility.yml",
                    "scripts/reproduce-paper.sh": "docs/auditoria/historico/reproduce-paper.sh.txt"}
        assert sha((ROOT / archived.get(file, file)).read_bytes()) == digest, file
        if file in prior:
            assert digest == prior[file], file
    if args.rc1_zip:
        assert sha(args.rc1_zip.read_bytes()) == manifest["rc1_archive_sha256"]
        with ZipFile(args.rc1_zip) as zip_file:
            base = "attentionlab-ai/"
            selected = {name[len(base):] for name in zip_file.namelist() if name.startswith(base)
                        and not name.endswith("/") and
                        (name[len(base):].startswith(PROTECTED) or name[len(base):] in REPRODUCTION)}
            assert selected == set(entries)
            for file in selected:
                assert sha(zip_file.read(base + file)) == entries[file], file
    print(f"PASS {len(entries)} archivos preservados; {len(prior)} hashes históricos validados"
          + (" contra el ZIP RC1." if args.rc1_zip else "."))


if __name__ == "__main__":
    main()
