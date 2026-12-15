# Attention AI Lab V3 - Hugging Face Docker Space
# Etapa 1: compila el frontend React/Vite.
FROM node:22-bookworm-slim@sha256:bb1bfa8eeb0ecbb463fc52f1b689d147b73f53cc57ab6cf0d22eb27504e27070 AS web-build

WORKDIR /build
COPY apps/web/package*.json ./
RUN npm ci
COPY apps/web/ ./
RUN npm run build

# Etapa 2: sirve API FastAPI + frontend estático en un solo puerto.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    ATTENTIONLAB_STATIC_DIR=/app/static

WORKDIR /app

# Dependencias exactas con hashes (apps/api/requirements.lock, generado con uv pip compile).
COPY apps/api/requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir --require-hashes --no-deps -r /app/requirements.lock

COPY apps/api/app /app/apps/api/app
COPY apps/api/attentionlab_core /app/apps/api/attentionlab_core
COPY models/manifest.json /app/models/manifest.json
COPY --from=web-build /build/dist /app/static

# Hugging Face Spaces ejecuta el contenedor con UID 1000.
RUN useradd --create-home --uid 1000 app
USER app

ENV PYTHONPATH=/app/apps/api
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request, os; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','7860')+'/api/health', timeout=4).read()" || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --no-proxy-headers --host 0.0.0.0 --port ${PORT:-7860}"]
