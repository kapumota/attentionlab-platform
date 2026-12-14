#!/usr/bin/env bash
set -euo pipefail
: "${HF_SPACE_URL:?Define HF_SPACE_URL con la URL directa del Space}"
export HF_SPACE_URL="${HF_SPACE_URL%/}"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DEFAULT_VERSION="$(sed -n 's/^APP_VERSION = "\(.*\)"$/\1/p' "$ROOT_DIR/apps/api/app/version.py")"
export EXPECTED_VERSION="${EXPECTED_VERSION:-$DEFAULT_VERSION}"
"${PYTHON_BIN:-python}" -E - <<'PY'
import json, os, urllib.request, urllib.error, urllib.parse, re
base=os.environ['HF_SPACE_URL']
def get(path, payload=None):
    req=urllib.request.Request(base+path,data=None if payload is None else json.dumps(payload).encode(),headers={'Content-Type':'application/json','User-Agent':'AttentionLab-smoke/1'})
    with urllib.request.urlopen(req,timeout=90) as r: return r.read()
html=get('/').decode(); assert 'id="root"' in html, 'No se sirvió frontend compilado'
assets=re.findall(r'<script[^>]+src="([^"]+)"',html); assert assets,'No hay bundle JS'
for a in assets:
    path=urllib.parse.urljoin('/',a); assert path.startswith('/') and not path.startswith('//'); assert len(get(path))>100
health=json.loads(get('/api/health')); assert health['status']=='ok' and health['version']==os.environ['EXPECTED_VERSION'], health
source = os.environ.get('EXPECTED_SOURCE_SHA')
if not source and urllib.parse.urlsplit(base).hostname != "127.0.0.1":
    raise SystemExit("El Space requiere EXPECTED_SOURCE_SHA")
if source and not re.fullmatch("[0-9a-f]{40}", source):
    raise SystemExit("SHA inválido")
release=json.loads(get('/release.json'))
assert release['source_sha']==(source or None), release
catalog=json.loads(get('/api/capacity/catalog')); assert len(catalog['models'])==11
r=json.loads(get('/api/capacity/plan',{'model_id':'qwen2.5-0.5b','context_length':32769,'weight_dtype':'int4_g128'})); assert r['status']=='UNSUPPORTED_CONFIGURATION' and not r['fits']
try: get('/api/capacity/plan',{'hf_config':{'model_type':'llama','num_hidden_layers':0}})
except urllib.error.HTTPError as e: assert e.code==422
else: raise AssertionError('configuración inválida aceptada')
assert get('/docs'); print('Smoke HTTP: frontend, JS, health, catálogo, contrato y docs OK. No sustituye prueba de navegador.')
PY
