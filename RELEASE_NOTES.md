# Attention AI Lab 3.0.1

Versión correctiva preparada para validación y publicación. Conserva la base estable 3.0.0, sus etiquetas y resultados científicos. Incorpora mantenimiento de seguridad, carga diferida de laboratorios y consistencia de versión.

## Funcionalidades

- Planificador analítico de capacidad de inferencia.
- Contabilidad de pesos y KV cache.
- Quince laboratorios matemáticos y computacionales.
- Visualización de atención real de Qwen2.5 0.5B.
- Paquete Python attentionlab-core.
- API FastAPI y frontend React.

## Validación de publicación

La publicación requiere:

- Pruebas de backend y frontend.
- Pruebas de navegador.
- Construcción y validación Docker.
- CI y reproducibilidad científica.
- Sync to Hugging Face Space.
- Comprobación de la versión y SHA desplegados.

## Límites de la evidencia científica

- L0: contabilidad analítica.
- L1: validación del modelo lógico del artículo.
- L2: piloto llama.cpp en CPU; vLLM pendiente.
- L3: mediciones NVML en GPU pendientes.
- Cinco modelos con acceso restringido pendientes de verificar.

Las investigaciones experimentales pendientes no constituyen
funcionalidades certificadas por esta versión.

Historial completo en CHANGELOG.md.
