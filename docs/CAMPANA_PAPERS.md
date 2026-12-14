# Campaña experimental para los papers

Este documento conecta el software con la evidencia que necesita cada artículo. El software ya produce L0 y el arnés ya registra L2 y L3, pero las corridas L2 con vLLM y L3 con NVML requieren una GPU y se ejecutan en tu máquina (RTX 4080 SUPER 16 GB, Ubuntu 24.04).

## Qué falta para cada artículo

| Artículo | Pregunta | Evidencia necesaria | Estado |
|---|---|---|---|
| Dimensionamiento lógico (EPG, aprobado) | Contabilidad de KV para MHA, GQA, SWA y latente | L0 y L1 | Completo y reproducible con `scripts/reproduce-paper-portable.sh` |
| Taxonomía de validación L0 a L3 | ¿Cuánto se aleja el cálculo analítico de lo que reporta el motor y de lo que mide la GPU, por tipo de atención? | Residuos L0 frente a L2 y L3 en GQA, SWA intercalada y MLA, con dos motores | Arnés listo; faltan las corridas |
| Paper A (throughput de decodificación) | Relación entre bytes leídos por token (pesos + KV) y tokens por segundo | Bytes por token de L0 más mediciones de throughput controladas | L0 listo. El arnés de este repo mide ventanas de tiempo del cliente, no un benchmark de throughput; esa parte vive en `kvdecode-lab` |

## Matriz mínima en la RTX 4080 SUPER

Solo modelos con dimensiones verificadas y que caben en 16 GB.

| Modelo | Atención | Motor y tipos de KV | Contextos |
|---|---|---|---|
| Qwen2.5 0.5B | GQA | vLLM BF16 y FP8; llama.cpp f16, q8_0, q4_0 | 4k, 16k, 32k |
| Qwen2.5 1.5B | GQA | igual | 4k, 16k, 32k |
| Qwen2.5 7B (INT4 AWQ en vLLM, Q4_K_M en llama.cpp) | GQA | igual | 4k, 16k, 32k |
| Qwen3 8B (INT4) | GQA con QK-norm | igual | 4k, 16k, 32k |
| Mistral 7B v0.3 (INT4) | GQA | igual | 4k, 16k, 32k |
| DeepSeek-V2-Lite (GGUF Q4 en llama.cpp) | MLA | llama.cpp f16 | 4k, 16k |

Para SWA intercalada (Gemma 2 y 3) primero hay que verificar sus `config.json` con acceso autorizado. Sin eso no entran a la campaña.

## Cómo correr un punto de la matriz

```bash
# vLLM + NVML (L2 y L3)
python -m pip install -r validation/requirements-vllm.txt   # vLLM 0.11.2 + NVML (validation/MOTORES.md)
PYTHONPATH=apps/api python -m validation.engines.run_pilot vllm \
  --model qwen2.5-1.5b --checkpoint "$SNAPSHOT" --revision "$REV" \
  --weight-dtype bf16 --kv-dtype bf16 --context 16384 --block-size 16 \
  --nvml-device 0 --sample-ms 50 --output validation/results/vllm-qwen15-16k-bf16

# llama.cpp (L2)
PYTHONPATH=apps/api python -m validation.engines.run_pilot llamacpp \
  --model qwen2.5-1.5b --checkpoint "$GGUF" --revision "$REV" --gguf-sha256 "$SHA" \
  --weight-dtype gguf --kv-dtype q8_0 --context 16384 --tokens 8 \
  --output validation/results/llamacpp-qwen15-16k-q8

# residuo L0 frente a L2 (repetir por corrida)
PYTHONPATH=apps/api python -m validation.engines.compare vllm --help
```

Cada corrida deja manifiesto con hashes, versión del motor, log completo y, con NVML, muestras de memoria. `compare` escribe una fila por magnitud con predicción, valor reportado, residuo relativo y estado (`ok` si el residuo es menor a 2 %, `explicar` si no).

## Reglas para que los resultados sean publicables

1. Fijar versiones (vLLM 0.11.2, llama.cpp por número de build, driver y CUDA) antes de la primera corrida y no cambiarlas durante la campaña.
2. Tres repeticiones por punto. Reportar mediana y rango.
3. Toda fila `explicar` necesita una causa documentada antes de usarse en un artículo (padding de bloques, workspace, CUDA graphs, buffers compartidos).
4. Un residuo L2 calculado con magnitudes que el motor reportó como entrada (por ejemplo, las celdas de llama.cpp) solo valida bytes por elemento. Decirlo en el texto.
5. Las diferencias entre L0, L2 y L3 son el resultado; no se presentan como novedad por sí mismas sin comparar con trabajos previos de estimación de memoria.
