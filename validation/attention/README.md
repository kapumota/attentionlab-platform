# Captura de atención real de Qwen2.5 0.5B Instruct

Se ejecutaron dos forwards causales de [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775), con pesos Apache-2.0. La salida es un tensor de probabilidades de atención posteriores al softmax. Para cada secuencia se conservaron 24 capas, 14 cabeceras Q y las matrices consulta × clave. El modelo utiliza dos grupos KV.

La ejecución usó CPU, PyTorch 2.9.1+cpu, Transformers 4.57.6, FP32, atención eager y `use_cache=False`. La app lee el JSON al abrir la pestaña y muestra valores redondeados a cuatro decimales. Capturar los pesos de atención ofrece una observación de esos dos forwards. Su uso como atribución causal de la salida requeriría una evaluación aparte. La captura tampoco mide VRAM ni rendimiento.

## Regeneración

En un entorno Python 3.12 aislado instala `validation/attention/requirements-cpu.txt`. Descarga a un directorio vacío `config.json`, `model.safetensors`, `tokenizer.json` y `tokenizer_config.json` de la revisión fijada. El script comprueba los cuatro SHA-256 antes de importar y ejecutar el modelo. Usa un destino distinto del fixture distribuido para comprobar una repetición.

```bash
python validation/attention/capture.py /ruta/al/snapshot /tmp/attention-repeat.json
cmp apps/web/src/data/real-attention.json /tmp/attention-repeat.json
```

En el mismo entorno ambas capturas coincidieron byte a byte. El fixture distribuido tiene SHA-256 `227079fec46da1148ea24f737f6e2fa437844806f8145eb87f6537cf102770f2`. En otra CPU o biblioteca matemática pueden aparecer diferencias de redondeo. La suite comprueba las formas, causalidad, suma de probabilidades por fila y vínculo con los hashes de la revisión. Los pesos del checkpoint quedan fuera de los artefactos.

## Frases con dependencias lejanas

El fixture distribuido usa dos frases cortas. Para que la pantalla muestre relaciones a distancia (sujeto y verbo separados por una subordinada, correferencia), regenera la captura en tu máquina con `frases-dependencias.txt`:

```bash
python validation/attention/capture.py /ruta/al/snapshot apps/web/src/data/real-attention.json \
  --prompts-file validation/attention/frases-dependencias.txt
```

Después actualiza el hash esperado en `apps/api/tests/test_attention_provenance_and_deployment.py` y el número de ejemplos. La interfaz admite cualquier cantidad de frases sin cambios.
