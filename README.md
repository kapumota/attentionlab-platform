---
title: Attention AI Lab
emoji: 🧠
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
fullWidth: true
short_description: ¿Cabe este LLM en tu GPU? Pesos y KV cache
---

# Attention AI Lab

**¿Cabe este modelo en mi GPU con este contexto?** Attention AI Lab responde esa pregunta para modelos reales a partir de su `config.json`. Separa la memoria en pesos y KV cache, y calcula el contexto máximo y el número máximo de conversaciones simultáneas. Es la pantalla de inicio del Space.

## Tres preguntas que responde

**1. ¿Qwen2.5 7B con 32k tokens cabe en una GPU de 16 GB?**

```bash
curl -s localhost:7860/api/capacity/plan -H 'content-type: application/json' \
  -d '{"model_id":"qwen2.5-7b","vram_gib":16,"context_length":32768}' | jq -r .verdict
```

En BF16 no cabe: faltan 1.54 GiB. Con pesos INT4 (`"weight_dtype":"int4_g128"`) la cota lógica es de 5 conversaciones de 32k, y con pesos INT4 más KV en FP8 (`"kv_dtype":"fp8"`) de 10. Son cotas L0 con reserva de runtime cero, no garantías de ejecución. Introduce la VRAM disponible y una reserva medida en tu motor. Los presets son nominales; no se infieren extensiones RoPE/YaRN. En Gemma 3 se calcula únicamente el componente textual, sin torre de visión ni proyector.

**2. ¿Por qué Gemma 3 12B admite más contexto que Llama 3.1 8B si tiene más parámetros?** Porque 40 de sus 48 capas solo guardan los últimos 1024 tokens. La vista "KV cache por capa" lo muestra capa por capa.

**3. ¿Mi modelo está en la lista?** Pega su `config.json` en la interfaz o envíalo como `hf_config` a la API. Se aceptan las familias `llama`, `mistral`, `qwen2`, `qwen3`, `gemma2`, `gemma3` y `deepseek_v2/v3`.

## Qué tan confiable es cada número

| Nivel | Significado | Estado |
|---|---|---|
| L0 | Contabilidad analítica desde `config.json` | Completo. Seis modelos del catálogo tienen dimensiones contrastadas con los encabezados de archivos SafeTensors; cinco (Llama, Gemma) tienen acceso restringido y se marcan "sin verificar" |
| L1 | Bytes de tensores materializados en PyTorch | Hecho para el modelo lógico del artículo |
| L2 | Valores que reporta el motor | Un piloto llama.cpp en CPU (Qwen2.5 0.5B). Verifica bytes por elemento, no el tamaño total, porque usa las celdas que reporta el motor. vLLM pendiente |
| L3 | Memoria medida con NVML | Arnés listo, sin corridas en GPU |

Lo que no se modela se declara: activaciones de prefill, CUDA graphs, workspace de kernels, contexto CUDA y fragmentación. No se reemplaza con constantes inventadas.

## Laboratorios

La pestaña "Laboratorios" tiene 15 ejemplos calculables a mano en cuatro áreas: fundamentos matemáticos, arquitecturas, ingeniería de inferencia e investigación. Cada uno trae fórmula, algoritmo, código, ejercicio con solución y fuentes primarias. Son material de apoyo para entender de dónde salen los números del planificador. Guía docente en [docs/LABORATORIOS.md](docs/LABORATORIOS.md).

La pestaña **Atención real** responde "¿a qué token mira el modelo?" con pesos reales de Qwen2.5 0.5B Instruct. Eliges un token y ves cómo reparte su atención, qué token pesa más, cuánto se lleva el primer token (attention sink) y cuánta atención quedaría fuera de una ventana deslizante. Hay 24 capas y 14 cabeceras de atención (attention heads), más el promedio.
[Protocolo de captura](validation/attention/README.md)

## Ejecutar

Requiere Python 3.12 y Node 22.16 o superior en la rama 22.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install --require-hashes --no-deps -r apps/api/requirements-dev.lock
npm --prefix apps/web ci && npm --prefix apps/web run check
ATTENTIONLAB_STATIC_DIR="$PWD/apps/web/dist" PYTHONPATH=apps/api \
  python -m uvicorn app.main:app --host 127.0.0.1 --port 7860
PYTHONPATH=apps/api python -m pytest apps/api/tests -q
```

## Más información

- [Alcance y preservación de ingeniería](docs/CIERRE_INGENIERIA.md)
- [Reglas para quien modifique el código](docs/REGLAS_DESARROLLO.md)
- [Despliegue en Hugging Face](docs/DESPLIEGUE.md)
- [Auditorías de versiones anteriores](docs/auditoria/)
- [Manifiesto del catálogo](models/manifest.json)
- [Protocolo de validación L2 y L3](validation/README.md)
- [Reproducción del artículo](paper/README_REPRODUCIBILIDAD.md). Ejecuta `bash scripts/reproduce-paper-portable.sh` desde un clon o ZIP.
- [Campaña experimental para los papers](docs/CAMPANA_PAPERS.md)
- [Paquete Python attentionlab-core](docs/PAQUETE_CORE.md)
- [Versiones fijadas de los motores de validación](validation/MOTORES.md)

Los módulos de la versión 1.x con datos sintéticos (RAG con embeddings por hash, MLLM con similitudes aleatorias, agentes con trazas fijas y el simulador de atención aleatorio) se eliminaron en la 3.0.0-rc5. Siguen disponibles en el historial de git y en el tag v1.2.0.

Licencia del código [MIT](LICENSE). Cada checkpoint conserva su propia licencia.
