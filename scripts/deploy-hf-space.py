#!/usr/bin/env python3
"""Prepara una instantánea del Space y sube sus archivos en un solo commit."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOW = (
    "LICENSE", "docs/MODELOS_SPACE.md", "Dockerfile", ".dockerignore", "models/manifest.json",
    "apps/api/requirements.txt", "apps/api/requirements.lock", "apps/api/app/**", "apps/api/attentionlab_core/**",
    "apps/web/package.json", "apps/web/package-lock.json", "apps/web/index.html",
    "apps/web/tsconfig.json", "apps/web/vite.config.ts", "apps/web/src/**",
    "apps/web/public/**",
)
IGNORE = ("__pycache__", "node_modules", "dist")
BINARY_SUFFIXES = {".gif", ".png", ".jpg", ".jpeg", ".webp", ".pdf", ".zip", ".gguf", ".safetensors", ".bin"}
REQUIRED = {
    "Dockerfile", "apps/api/app/main.py", "apps/api/attentionlab_core/capacity.py",
    "apps/web/src/main.tsx", "apps/web/src/data/real-attention.json",
    "apps/web/package-lock.json", "apps/api/requirements.txt", "apps/api/requirements.lock",
}
SPACE_ID = re.compile(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+")
COMMIT = re.compile(r"[0-9a-f]{40}")


def selected_files(root: Path = ROOT) -> list[str]:
    files = set()
    for pattern in ALLOW:
        if pattern.endswith("/**"):
            directory = root / pattern[:-3]
            candidates = directory.rglob("*")
        else:
            candidates = [root / pattern]
        for path in candidates:
            rel = path.relative_to(root)
            if not path.is_file() or set(rel.parts) & set(IGNORE) or path.suffix == ".pyc":
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"enlace fuera de la instantánea: {rel}")
            files.add(rel.as_posix())
    ordered = sorted(files)
    check(ordered)
    return ordered


def check(files: list[str]) -> None:
    if missing := REQUIRED - set(files):
        raise ValueError(f"faltan archivos requeridos: {sorted(missing)}")
    if binaries := [name for name in sorted(files) if Path(name).suffix.lower() in BINARY_SUFFIXES]:
        raise ValueError(f"binarios en la instantánea: {binaries}")


def stage_snapshot(root: Path, target: Path, source_sha: str | None) -> list[str]:
    if source_sha and not COMMIT.fullmatch(source_sha):
        raise ValueError("la revisión Git debe tener 40 caracteres hexadecimales")
    files = selected_files(root)
    target.mkdir()
    for name in files:
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, destination)
    about = (root / "README.md").read_text(encoding="utf-8").split("---", 2)[1]
    (target / "README.md").write_text(
        f"---{about}---\n\n# Attention AI Lab\n\n"
        "Planificador L0, quince laboratorios y explorador de atención real en CPU.\n\n"
        "[Licencias y procedencia de modelos](docs/MODELOS_SPACE.md)\n\n"
        "[Código, guía docente y evidencias](https://github.com/kapumota/attentionlab-platform)\n",
        encoding="utf-8",
    )
    public = target / "apps/web/public"
    public.mkdir(exist_ok=True)
    (public / "release.json").write_text(json.dumps({"source_sha": source_sha}) + "\n", encoding="utf-8")
    return sorted(set(files) | {"README.md", "apps/web/public/release.json"})


# Solo se podan carpetas que este despliegue controla por completo. Así no quedan
# en el Space componentes o routers de versiones anteriores que la imagen compila,
# y no se tocan archivos ajenos en la raíz del Space (.gitattributes nunca se borra).
MANAGED_PRUNE = ["apps/*", "models/*"]


def upload(api, space_id: str, staged: Path, source_sha: str):
    # El commit padre fijado impide pisar un despliegue simultáneo.
    remote = api.repo_info(repo_id=space_id, repo_type="space")
    if not remote.sha:
        raise ValueError("el Space no devolvió un commit padre")
    return api.upload_folder(
        repo_id=space_id, repo_type="space", folder_path=str(staged),
        revision="main", parent_commit=remote.sha, delete_patterns=MANAGED_PRUNE,
        commit_message=f"Attention AI Lab · GitHub {source_sha[:12]}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--stage-dir", type=Path)
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--publish", action="store_true")
    parser.add_argument("--space-id", default=os.environ.get("HF_SPACE_ID"))
    parser.add_argument("--source-sha", default=os.environ.get("GITHUB_SHA"))
    args = parser.parse_args()
    if args.publish and not (args.space_id and SPACE_ID.fullmatch(args.space_id)
                             and args.source_sha and COMMIT.fullmatch(args.source_sha)
                             and os.environ.get("HF_TOKEN")):
        parser.error("--publish requiere ID válido, revisión Git y HF_TOKEN")
    if args.stage_dir:
        print("\n".join(stage_snapshot(ROOT, args.stage_dir.resolve(), args.source_sha)))
        return
    with tempfile.TemporaryDirectory(prefix="attentionlab-space-") as directory:
        target = Path(directory) / "snapshot"
        files = stage_snapshot(ROOT, target, args.source_sha)
        if args.dry_run:
            print("\n".join(files))
        else:
            from huggingface_hub import HfApi
            api = HfApi(token=os.environ["HF_TOKEN"])
            print(upload(api, args.space_id, target, args.source_sha).commit_url)


if __name__ == "__main__":
    main()
