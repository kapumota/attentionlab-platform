# Validación experimental de capacidad

| Nivel | Magnitud | Evidencia disponible en V3 |
|---|---|---|
| L0 | Contabilidad lógica y nominal | Catálogo, invariantes y tests de paridad |
| L1 | Tensores materializados y verificaciones controladas | Perfil histórico del artículo |
| L2 | Lo que informa un motor concreto | Piloto llama.cpp CPU para KV homogénea; otros layouts pendientes de corrida |
| L3 | VRAM física muestreada por NVML | Captura implementada; GPU pendiente |

Verifica primero los pesos, el tipo de modelo y el layout. Los resultados aquí se limitan a Attention AI Lab y a los artefactos históricos identificados. El repositorio `kvdecode-lab` tiene su propio protocolo.

## Piloto llama.cpp en CPU

Usa un binario `llama-server` en PATH y el [GGUF publicado por Qwen en la revisión fijada](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67). El SHA-256 debe corresponder al publicado por Hugging Face. El reporte registra por separado la revisión GGUF y los datos de contabilidad del modelo base.

```bash
PYTHONPATH=apps/api python -m validation.engines.run_pilot llamacpp \
  --model qwen2.5-0.5b --checkpoint "$GGUF" \
  --revision 9217f5db79a29953eb74d5343926648285ec7e67 \
  --gguf-sha256 74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db \
  --weight-dtype gguf --kv-dtype fp16 --context 512 --tokens 8 \
  --output validation/results/llamacpp-cpu
```

## Piloto vLLM y NVML

Usa vLLM 0.11.2, un único dispositivo y tensor parallel 1. Proporciona un directorio `snapshots/<revision>` de una entrada con cabeceras verificadas. El arnés verifica el SHA-256 de cada shard contra Hugging Face y el de su cabecera. Necesita el tokenizer local. El adaptador captura el layout entregado al worker, incluyendo grupos, páginas, dtype, cantidad de bloques y mapa de buffers compartidos. Su API interna está fijada a esa versión.

```bash
python -m pip install -r validation/requirements-vllm.txt   # vLLM 0.11.2 + NVML (validation/MOTORES.md)
PYTHONPATH=apps/api python -m validation.engines.run_pilot vllm \
  --model qwen2.5-0.5b --checkpoint "$SNAPSHOT" --revision "$MODEL_REVISION" \
  --weight-dtype bf16 --kv-dtype bf16 --context 4096 --block-size 16 \
  --nvml-device 0 --sample-ms 50 --output validation/results/vllm-pilot
```

El arnés espera readiness y exige un stream SSE completo con texto. Guarda comando, versión, hashes, eventos monotónicos, salidas y causa de fallo. Con NVML guarda métricas del dispositivo y, si están disponibles, de los PIDs del grupo del motor. La primera salida SSE separa las ventanas de observación del cliente. Los límites de estas ventanas incluyen cola y transporte. La frecuencia de captura limita la resolución del máximo observado.

Para calcular discrepancias, usa `python -m validation.engines.compare --help` y proporciona los valores del manifiesto, incluyendo la versión exacta, el log y el hash registrado. El comparador de vLLM verifica los grupos por membresía y bytes por página y capa. Los buffers compartidos figuran en el plan del motor y se conservan por separado. llama.cpp compara las celdas y grupos identificables del log. Un layout ambiguo, una representación MLA ausente o un dtype mixto provocan rechazo de la comparación.

El [piloto de esta versión](../evidence/v3/llamacpp-cpu/comparison.csv) comparó 24 capas, 512 celdas y FP16 con llama.cpp b7200. Los 6.00 MiB coinciden con la precisión del log. Este punto condiciona L0 a las celdas informadas por el motor y aporta una comprobación de contabilidad. La cobertura de layouts híbridos, validación L3 y campaña confirmatoria siguen pendientes.
