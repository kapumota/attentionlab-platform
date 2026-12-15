# Desplegar y verificar Attention AI Lab V3

La imagen usa dos etapas. Node compila el frontend y FastAPI sirve la compilación y la API en el puerto 7860. La segunda etapa usa Python 3.12 y UID 1000. Funciona en un Space CPU básico; todo el cálculo es analítico y no carga modelos. La configuración sigue el [manual oficial de Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker).

## Validación del commit candidato

```bash
python -m pip install --require-hashes --no-deps -r apps/api/requirements-dev.lock
PYTHONPATH=apps/api python -m pytest apps/api/tests -q
python scripts/verify-preservation-v3.py
npm --prefix apps/web ci
npm --prefix apps/web run check
(cd apps/web && npx playwright install --with-deps chromium)
bash scripts/validate-browser.sh
bash scripts/validate-docker.sh
```

`validate-browser.sh` inicia Uvicorn con el bundle compilado, verifica HTTP y prueba ambos tamaños de pantalla en Chromium. `validate-docker.sh` ejecuta `docker build` y `docker run`, verifica HTTP contra el contenedor y elimina el contenedor de prueba al finalizar. Si Docker requiere permisos, usa un runner ya autorizado con acceso al daemon.

## Límites de la API pública

El frontend servido por FastAPI y el proxy Vite son del mismo origen. Para clientes web de otro origen, configurar `ATTENTIONLAB_CORS_ORIGINS` con una lista de orígenes completos separados por comas (sin comodín). No es un mecanismo de autenticación. Los POST a `/api/` tienen un máximo de 256 KiB y un límite por proceso de 120 solicitudes por peer ASGI y 600 globales en una ventana fija de 60 segundos. La respuesta 429 incluye `Retry-After`. El contenedor ejecuta Uvicorn con `--no-proxy-headers`; no se aceptan cabeceras de IP reenviadas como identidad del cliente. Detrás de un proxy compartido, varios usuarios pueden compartir el límite de 120 POST/minuto. No se ha medido la distribución de peers del Space. Los límites se mantienen hasta disponer de evidencia operativa; no equivalen a cuotas por usuario ni sustituyen el control distribuido del proxy perimetral.

Se conserva el identificador público `kapumota/attentio-ai-lab` por compatibilidad con enlaces publicados.

## Sincronización después de la revisión

1. Abre un PR del candidato y verifica CI incluyendo el job de build y smoke Docker.
2. En GitHub crea el environment `huggingface-production`. Configura `HF_SPACE_ID` como `usuario/space`, `HF_SPACE_URL` como la URL pública `https://….hf.space` y `HF_TOKEN` como secreto con permiso de escritura del Space designado.
3. Tras aprobación y merge, ejecuta manualmente **Sync to Hugging Face Space** desde `main` y confirma la revisión. El workflow repite CI y aplica el smoke Docker a la instantánea filtrada. El publicador fija el commit padre del Space y sube sus archivos en un commit. Del Space se podan solo `apps/` y `models/`, para que no queden archivos de versiones anteriores dentro de la imagen; el resto se conserva. `python scripts/deploy-hf-space.py --dry-run` muestra la lista.
4. Confirma en los logs de Hugging Face el commit construido. Ejecuta las pruebas de URL y navegador del Space.

```bash
EXPECTED_SOURCE_SHA="$(git rev-parse HEAD)" HF_SPACE_URL=https://usuario-space.hf.space bash scripts/validate-hf-space.sh
BASE_URL=https://usuario-space.hf.space npm --prefix apps/web run browser
```

El smoke comprueba HTML, JavaScript, health con versión, catálogo, solicitudes válidas e inválidas y documentación. El workflow exige además que `/release.json` identifique el SHA de GitHub revisado. El navegador valida las cuatro áreas y los dos tamaños de pantalla. Conserva los logs del workflow y del Space asociados al commit. Registra la revisión efectivamente desplegada después de la aprobación.


## Verificar la instantánea local

```bash
test -z "$(git status --porcelain)" || exit 1
export EXPECTED_SOURCE_SHA="$(git rev-parse HEAD)"
stage="$(mktemp -d)/snapshot"
python scripts/deploy-hf-space.py --source-sha "$EXPECTED_SOURCE_SHA" --stage-dir "$stage"
bash scripts/validate-docker.sh "$stage"
```
