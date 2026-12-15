### Changelog

Entradas de la más reciente a la más antigua.

#### v3.0.1 - Mantenimiento

- Auditoría mensual de dependencias de solo lectura, sin actualización automática.
- Carga diferida de laboratorios y KaTeX; los datos de atención real conservan su carga diferida.
- Coherencia del versionado y del nombre del paquete privado raíz.
- Límite HTTP por peer ASGI explícito en el contenedor, sin confiar en IP reenviada.
- Entrada compatible al perfil CPU histórico y nombres de pruebas por comportamiento.

#### v3.0.0 - Versión estable

- Consolidación de las correcciones de RC6.
- Referencia MHA corregida para MLA, veredictos L0 explícitos y advertencias de alcance.
- Límites HTTP, orígenes CORS explícitos y acciones fijadas por SHA.
- Unificación de versiones del backend, frontend y paquete Python.
- Publicación condicionada a las validaciones de software y despliegue.
- Preservación de los artefactos y resultados científicos.

#### v3.0.0-rc6 - Cierre de ingeniería

- Aislamiento de las pruebas HTTP y de navegador.
- Protección del renderizado matemático.
- Validación de Docker y Hugging Face por revisión.
- Reorganización de las reglas de desarrollo.
- Construcción aislada del paquete Python.
- Ampliación de las pruebas de regresión.

#### v3.0.0-rc5 - Sin deuda heredada y dependencias fijadas

#### Eliminado

- Módulos de la 1.x con datos sintéticos: routers y servicios de RAG (embeddings por hash), MLLM (similitudes aleatorias), agentes y agent debugger (trazas fijas), experimentos (almacén global), modelos reales, simulador de atención con matrices aleatorias, validador de arquitecturas y rutas de aprendizaje de la API. También la variable `ATTENTIONLAB_ENABLE_LEGACY`, el frontend heredado (`apps/web/legacy/`), los GIF de la interfaz 1.x, los tutoriales y la documentación de esas funciones, los ejemplos JSON asociados, `packages/shared-contracts`, `model_adapters/` y `requirements-v1.1.optional.txt`.
- `python-multipart`, que solo servía a la carga de documentos del RAG.

#### Cambiado

- La API pública queda en cuatro rutas: `/api/health`, `/api/capacity/catalog`, `/api/capacity/plan` y `/api/llm/estimate`. `/api/health` devuelve solo estado, versión y modo.
- Dependencias Python instaladas desde `requirements.lock` y `requirements-dev.lock` con `--require-hashes` en Docker y CI. `make lock` los regenera.
- `make pin-docker` fija las imágenes base por digest; CI avisa mientras no estén fijadas.
- vLLM 0.11.2 y llama.cpp b7200 fijados en `validation/requirements-vllm.txt` y `validation/MOTORES.md`.
- Documentación reorganizada: `docs/DESPLIEGUE.md`, `docs/LABORATORIOS.md`, `docs/PAQUETE_CORE.md`, `docs/CAMPANA_PAPERS.md` y auditorías en `docs/auditoria/`.
- `Makefile`, `package.json` raíz y `docker-compose.yml` toman la versión de `apps/api/app/version.py` o están alineados con ella.

#### v3.0.0-rc4 - Atención explicada y despliegue limpio

- "Atención real" pasa de una tabla de números a un análisis por token: barras de atención, token dominante con y sin el primer token, nota sobre attention sink y atención perdida con una ventana deslizante.
- Tokens sin el marcador `Ġ`; promedio de las 14 cabeceras como vista por defecto.
- `validation/attention/capture.py --prompts-file` y `frases-dependencias.txt` para capturar frases con dependencias lejanas.
- El despliegue poda `apps/` y `models/` en el Space; antes quedaban archivos de la 1.x que la imagen compilaba.
- `CLAUDE.md` actualizado al paquete `attentionlab-core`; `RELEASE_NOTES.md` recupera la lista de pendientes.
- `docs/CAMPANA_PAPERS.md` con la matriz experimental para los artículos.
- Pruebas de coherencia de versión entre la app y el paquete, y de las funciones de análisis de atención.

#### v3.0.0-rc3 - Atención real, paquete portátil y reproducción

- Captura reproducible de dos forwards de Qwen, navegable por capa y cabecera en la app.
- `attentionlab-core` instalable sin dependencias externas.
- Reproducción y verificación independiente de las 71 configuraciones desde el ZIP.
- Instantánea de despliegue con commit padre y verificación de SHA; preserva los archivos remotos fuera del conjunto gestionado.

#### v3.0.0-rc2 - El planificador vuelve a ser la portada

#### Cambiado

- La portada es el planificador "¿Cabe este modelo en tu GPU?". Los 15 laboratorios pasan a una pestaña propia con sus cuatro áreas como subsecciones.
- Modelo por defecto Qwen2.5 7B, con dimensiones contrastadas; antes era Llama 3.1 8B, marcado "sin verificar".
- El README abre con la pregunta y tres ejemplos de uso.
- La sincronización con Hugging Face sube una instantánea con `scripts/deploy-hf-space.py` (64 archivos, sin binarios ni historial git) en lugar de empujar el repositorio completo, que contiene GIFs y PNG sin LFS.
- `AUDIT_RC1.md`, `AUDIT_PRESERVATION.json` y `PRESERVATION_V3.json` pasan a `docs/auditoria/`.
- Versión esperada por los scripts de smoke leída de `apps/api/app/version.py`.

#### Corregido

- La tarjeta de contexto máximo decía "limitado por config" aunque el límite fuera la memoria. Ahora indica cuál de los dos limita y formatea ambos valores igual.
- La columna "¿Cabe?" decía "L0 condicional" en casi todas las filas. Ahora dice sí, no, excede contexto o límite desconocido.
- Un `config.json` sin `max_position_embeddings` se mostraba como "fuera de contexto"; ahora se informa que el límite es desconocido.
- Concordancia de los veredictos en API e interfaz ("1 conversación ocupa", "no cabe ninguna").
- `engine_version` del CSV de evidencia L2 contenía cuatro líneas del log con rutas locales; ahora guarda una sola línea y el texto completo sigue en el manifiesto con hash.
- `/api/health` dejó de exponer `v04_ready`.

#### Agregado

- `CLAUDE.md` con la regla de procedencia y los límites del proyecto.
- Pruebas metamórficas explícitas del planificador.

#### v3.0.0-rc1 - Reconstrucción docente y auditoría de inferencia

- Quince laboratorios deterministas en cuatro áreas con ejercicios y referencias primarias.
- Contratos públicos, contabilidad nominal, paridad numérica y navegación auditados.
- Seis checkpoints contrastados por cabeceras SafeTensors; cinco entradas gated pendientes.
- Arnés de piloto llama.cpp/vLLM y captura NVML, con piloto llama.cpp ejecutado en CPU.
- Preservación científica incluida. La certificación Docker/Space, vLLM real y L3 quedan abiertas.

#### v2.1.0-rc1 - Auditoría adversarial

Ver `docs/auditoria/AUDIT_RC1.md`.

#### v2.0.0 - Planificador de capacidad para modelos reales

El proyecto pasa de laboratorio didáctico con datos sintéticos a una herramienta que responde una pregunta concreta: si un modelo real cabe en una GPU con un contexto y una concurrencia dados.

#### Agregado

- `apps/api/app/core/`: núcleo que lee `config.json` de Hugging Face (Llama, Mistral, Qwen2/3, Phi-3, Gemma 2/3, DeepSeek-V2/V3) y calcula pesos, KV cache por capa, contexto máximo y concurrencia máxima.
- `head_dim` explícito, patrones de capas con ventana (Gemma 2 alterno, Gemma 3 5:1), MLA exacto (`kv_lora_rank + qk_rope_head_dim`), KV q8_0/q4_0 con escala por bloque, paginación de 16 tokens y unidades GiB.
- Contador de parámetros verificado contra las cifras publicadas de 10 modelos (error menor al 1 %).
- Endpoints `GET /api/capacity/catalog` y `POST /api/capacity/plan`.
- Frontend nuevo con tres vistas: "¿Cabe en mi GPU?", "Qué ocupa la KV cache" y "Método y validación". Calcula en el navegador con una copia TypeScript verificada por paridad contra Python.
- Arnés de validación L2 en `validation/engines/` para comparar con los logs de vLLM y llama.cpp.
- Pruebas de propiedades (Hypothesis) que verifican que contexto y concurrencia máximos son cotas exactas.

#### Corregido

- `llm_metrics`: se eliminaron `perplexity_proxy` y `tokens_per_second_proxy`, fórmulas sin fuente presentadas como métricas. Se agregan avisos cuando `kv_heads` excede o no divide a `query_heads`.
- `attention`: la máscara de ventana era bidireccional (`|i-j| <= W`) y no coincidía con la KV cache causal; ahora es `i-W < j <= i`. Top-k ya no selecciona tokens futuros. `relative_cost` pasa a ser la fracción exacta de pares en lugar de constantes (0.5 causal, piso 0.06 en GQA).
- `architecture`: la validez se decidía buscando la palabra "debería" en los mensajes y el servicio mutaba la entrada del cliente. Ahora hay errores explícitos y se valida que `heads` sea múltiplo de `kv_heads`.
- CORS con `allow_origins=*` y `allow_credentials=True` (combinación inválida).
- Versión unificada en `app/version.py`; antes coexistían 1.1.0-dev y 1.2.0.
- Docker con Node 22, Python 3.12 (igual que CI) y usuario sin privilegios (UID 1000).

#### Desactivado por defecto

- RAG (embeddings por hash SHA-256), MLLM (similitudes aleatorias), agentes y agent debugger (trazas y pesos de groundedness fijos), experimentos y modelos reales. En un Space público compartían estado mutable entre visitantes. Se activan con `ATTENTIONLAB_ENABLE_LEGACY=true`. El frontend anterior quedó en `apps/web/legacy/`.

#### Sin cambios

- Modelo lógico del artículo (`llm_metrics`, `sliding_window`, `composition`, `budget_inversion`) y sus datos. `scripts/reproduce-paper.sh` produce los mismos SHA-256.

#### v1.2.0 - Portfolio educativo de IA generativa

#### Agregado

- KV Cache Estimator como hero feature para comparar MHA, GQA, SWA y MLA.
- Learning Path de KV Cache con checkpoints y quiz de feedback inmediato.
- Agent Debugger Timeline con estados por paso, tool calls simulados y reporte técnico copiable.
- Learning Path de Agent Debugger para depurar agentes paso a paso.
- Validación técnica reproducible del KV Cache Estimator.
- Quality Gate para validaciones obligatorias.
- Release Checklist para publicación controlada.
- Workflow CI para documentación, backend y frontend.
- Script único `make validate`.
- Publicación en Hugging Face Space.

#### Cambiado

- El README fue reorganizado como página de portfolio.
- La identidad pública se normaliza como **Attention AI Lab**.
- El repositorio mantiene el slug `attentionlab-ai` por compatibilidad.
- La documentación se alinea con la versión pública `v1.2.0`.
- Los comandos Docker usan la imagen `attention-ai-lab:v1.2.0`.

#### Eliminado

- Screenshots obsoletos del inicio del proyecto.
- Referencias documentales a capturas antiguas no representativas.

#### Límites

- Attention AI Lab es una herramienta didáctica y reproducible.
- No es un LLM entrenado desde cero.
- No es un RAG productivo.
- No es un benchmark real de rendimiento.
- No reemplaza profilers de GPU ni frameworks productivos de agentes.
