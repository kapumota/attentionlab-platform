# Attention AI Lab 3.0.0-rc6

Candidato de ingeniería. Construcción aislada del wheel, bloqueos con hashes y controles de integración.

## Historial RC5

Versión candidata. No está publicada en el Space, que todavía sirve la 1.1.0-dev.

## Qué es

Un planificador que responde si un modelo real cabe en una GPU con un contexto y una concurrencia dados, a partir de su `config.json`. Desglosa pesos y KV cache, y calcula el contexto máximo y las conversaciones máximas. Incluye 15 laboratorios calculables a mano, una pantalla de atención real de Qwen2.5 0.5B y el paquete `attentionlab-core` sin dependencias.

## Cambios desde la rc4

- Se eliminaron todos los módulos heredados con datos sintéticos. La API pública tiene cuatro rutas y el frontend no depende de ninguna.
- Dependencias Python con hashes en Docker y CI; motores de validación con versión fijada.
- Documentación reducida a lo vigente.

## Nivel de evidencia

- L0 completo para las familias soportadas. Seis modelos del catálogo tienen dimensiones contrastadas con cabeceras SafeTensors; cinco con acceso restringido siguen sin verificar.
- L1 solo para el modelo lógico del artículo.
- L2 con un piloto de llama.cpp en CPU que verifica bytes por elemento. vLLM pendiente.
- L3 sin corridas en GPU.

## Pendiente antes de publicar

1. Abrir el PR para que CI construya la imagen Docker por primera vez, y ejecutar `make pin-docker` en una máquina con Docker para fijar las imágenes base.
2. Ejecutar el workflow "Sync to Hugging Face Space" y `scripts/validate-hf-space.sh` contra el Space.
3. Corridas L2 con vLLM y L3 con NVML en la RTX 4080 SUPER (`docs/CAMPANA_PAPERS.md`).
4. Verificar los cinco `config.json` con acceso restringido (Llama 3.x, Gemma 2/3).
5. Opcional: regenerar la captura de atención con `validation/attention/frases-dependencias.txt` para mostrar dependencias lejanas.

Historial completo en `CHANGELOG.md`.
