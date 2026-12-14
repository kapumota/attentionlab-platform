# Auditoría adversarial y corrección localizada, 2.1.0-rc1

Base: ZIP entregado attentionlab-ai-v2.0.0.zip. No se modificó GitHub ni Hugging Face. RC1 no es release científico ni validación integral.

## Resultados ejecutados

- Python 3.13.5, FastAPI 0.128.2, Pydantic 2.13.5: 103 tests aprobados; cuatro módulos no colectados por ausencia de Hypothesis. No afirmar cobertura completa. 19 nuevos casos de regresión.
- Node 22.16.0: 99 casos de paridad Python/TS y ocho entradas inválidas de TS. No sustituye compilación ni navegador.
- npm ci offline no disponible: tarball Vite no cacheado; intento online no completado. Docker ausente. Space público no verificable en esta sesión. No declarar frontend compilado o Space operativo.
- Preservación: AUDIT_PRESERVATION.json contiene SHA-256 de archivos históricos verificados contra ZIP original.

## Cambios

- L0: separa límite de memoria y límite declarado, estado condicional e incompatibilidad; límite desconocido no certifica viabilidad; inversión binaria corregida para cotas arbitrarias.
- Valida dimensiones, capas, tipos y rangos, evita errores HTTP 500 observados y resultados negativos. Retira phi3 del soporte anunciado por falta de verificación específica. Rechaza biases no modelados. No es un validador universal de Transformers.
- UI: bloquea resultados de config inválida, controla rangos, distingue barridos hipotéticos, evita presentar L0 como capacidad garantizada. Añade laboratorio determinista de Q/K/V, máscaras, softmax, GQA/MQA y RoPE; conceptos de inferencia, RAG, MLLM y agentes explicados sin resultados fingidos.
- L2: rechaza layouts no soportados, verifica dtype de log, normaliza f16 a fp16 para comparar, rechaza logs sin magnitudes y exige manifiesto, hash y versiones. Identidad todavía requiere contrastar comando y checkpoint. L3 pendiente.
- HF: conserva SDK Docker, app_port 7860 y UID 1000; smoke test verifica HTML, JS, versión y contrato API; CI añade build Docker. No se ejecutó contenedor en esta sesión.
- Catálogo: script de recuperación de originales con revisión inmutable, SHA-256 y reporte; sin descarga certificada en esta ejecución.

## Gates pendientes (NO-GO publicación)

1. Descargar y revisar los 11 configs originales con autorización de modelos gated; comparar tensor shapes/checkpoints y contabilizar parámetros específicos, escalas, padding y layouts. Verificar soporte por versiones de Transformers y motores.
2. Ejecutar suite completa con Hypothesis y versión Python del Dockerfile; ampliar casos de exactitud, tipos y límites de JS. Revisión de seguridad y dependencias completas.
3. `npm ci`, `npm run check`, prueba real de navegador escritorio/móvil en cuatro vistas, Docker y smoke local; resolver errores antes de desplegar. Ejecutar workflow de sincronización manual con credenciales propias y validar Space; no publicar en caso de error.
4. L2 por grupos SWA/MLA; identidad automatizada del checkpoint; L3 NVML. Piloto y revisión del protocolo antes de campaña confirmatoria. No afirmar novedad científica solo por discrepancia L0/L2/L3.

## Comandos

```bash
PYTHONPATH=apps/api python scripts/verify-hf-configs.py
python -m pip install -r apps/api/requirements-dev.txt
PYTHONPATH=apps/api python -m pytest apps/api/tests -q
npm --prefix apps/web ci
npm --prefix apps/web run check
bash scripts/validate-docker.sh
HF_SPACE_URL=https://kapumota-attentio-ai-lab.hf.space bash scripts/validate-hf-space.sh
```
