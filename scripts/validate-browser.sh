#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset EXPECTED_SOURCE_SHA EXPECTED_VERSION
export ATTENTIONLAB_STATIC_DIR="$PWD/apps/web/dist"
export PYTHONPATH="$PWD/apps/api"
# Reservar el puerto hasta entregarlo al servidor sin competir con otro proceso.
"${PYTHON_BIN:-python}" - <<'PY'
import os, socket, subprocess, sys, time, urllib.request

with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    fd = listener.fileno()
    base = f"http://127.0.0.1:{listener.getsockname()[1]}"
    env = dict(os.environ, BASE_URL=base, HF_SPACE_URL=base)
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--fd", str(fd)],
        pass_fds=(fd,), stdin=subprocess.DEVNULL)
    try:
        for _ in range(50):
            if server.poll() is not None:
                raise SystemExit("Falló el arranque de Uvicorn")
            try:
                with urllib.request.urlopen(base + "/api/health", timeout=1):
                    break
            except OSError:
                time.sleep(0.2)
        else:
            raise SystemExit("El servidor local no respondió")
        subprocess.run(["bash", "scripts/validate-hf-space.sh"], env=env, check=True)
        subprocess.run(["npm", "--prefix", "apps/web", "run", "browser"], env=env, check=True)
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
PY
