# Auditoría y dictámenes · Attention AI Lab 3.0.0-rc1

**Fecha:** 8 de diciembre de 2026. **Base:** ZIP `attentionlab-ai-v2.1.0-rc1-audit(1).zip`; contraste con `kapumota/attentionlab-ai` en `ccdb91fd2fb068beda7a714f1cca98bad36e9fda`. La RC conserva los cambios RC1 y amplía las pruebas sobre el código ejecutado. Los archivos del artículo no se regeneraron.

## Matriz de defectos

Las líneas se refieren a la versión corregida. Las pruebas Python nuevas están en `apps/api/tests/test_v3_audit.py`, salvo indicación.

| Hallazgo y ubicación | Contraejemplo reproducible y causa | Resolución y evidencia |
|---|---|---|
| Contrato de tipos y errores JSON en `routers/capacity.py:18`, `main.py:47` | POST con `context_length: true`, `concurrency: "1"` o `vram_gib: NaN`. Coerción involuntaria y error JSON que podía reemitir valores no finitos. | Campos estrictos y cuerpo de error 422 con ubicación y motivo. `test_capacity_rejects_type_coercion_and_non_finite_json`. |
| Límites antes de deserializar en `core/http_limits.py:6` | POST por dos fragmentos de 200 000 y 80 000 bytes. La comprobación previa solo miraba el dict de configuración ya deserializado. | Límite efectivo de 256 KiB en POST públicos. `test_body_limit_precedes_json_parsing_for_chunked_requests`. |
| Logits alterados en `services/attention.py:86` | Matriz de puntajes iguales y temperatura 1. La perturbación de cabecera se aplicaba incluso a los datos explícitos y la máscara sparse se calculaba sobre una matriz distinta de la puntuada. | Perturbación solo en ejemplos sintéticos; selección sparse sobre los mismos logits mostrados; respuesta identifica origen y métrica. `test_softmax_iterator_and_explicit_logits` y pruebas de máscaras RC1. |
| Logits no finitos y generadores en `schemas/contracts.py:31`, `services/attention.py:62` | Temperatura 10⁻³⁰⁰ o puntaje 10³⁰⁸ desbordaban el cociente; el softmax consumía un iterable dos veces. | Cotas explícitas, 422 para magnitudes fuera del dominio y materialización única del iterable. Regresiones de overflow y softmax con iterador. |
| Layouts pedagógicos inválidos en `services/architecture.py:6`, `schemas/contracts.py:31` | SWA sin ventana, MLA con rango > dimensión o GQA con Hq/Hkv=8/3. Los bloques incompletos podían quedar válidos. | Validación estructural y de agrupación. `test_architecture_and_quiz_contracts`. |
| Estado y tipos de aprendizaje, `routers/learning.py:29`, `routers/health.py:14` | `respuestas: []` llegaba a `.get`; health podía anunciar adaptadores con rutas legadas apagadas. | Esquema tipado y health ligado al estado de la instancia. Regresiones de contrato y aislamiento de adaptadores. |
| Modelo fuera del dominio en `core/model_spec.py:132,243`, `capacity/core.ts:102` | Config Qwen con `architectures=["Qwen2ForSequenceClassification"]` o un wrapper ajeno con `text_config` válido. El selector se guiaba por un campo suelto. | Familias/variantes reconocidas, wrapper textual Gemma 3 explícito y validación paralela de tipos. Regresión Python y casos adversariales TS. |
| Cuantización de parámetros auxiliares en `core/model_spec.py:183,202`, `capacity/core.ts:267` | INT8 de Qwen2.5 0.5B cobraba 1 B por bias de QKV al incluirlo en el total de proyecciones. Los QR/KV RMSNorm y routers también se mezclaban con matrices cuantizables. | Biases, normalizaciones y router se cobran a 16 bits en el escenario nominal. `test_weights_keep_qwen_biases_and_norms_in_16_bits`, paridad y auditoría de shapes. |
| Desempate binario de capacidad en `capacity/core.ts:289–405` | Qwen 0.5B, contexto 16, VRAM 2 GiB, INT4 y reserva 1.3729782581329346. Subtracción IEEE-754 podía devolver un cero favorable al navegador. | Comparación de presupuestos en subunidades discretas con enteros BigInt y decimales racionales. `test_capacity_decimal_fit_boundary` y fixture a ambos lados del límite. |
| Accesibilidad y estados del planificador en `App.tsx:24`, `views/CapacityView.tsx:42`, `views/CacheView.tsx:28` | Selectores de modelo dependían de etiquetas que incluían los textos de opciones; la tabla cambiaba el estado solo con clic de fila; JSON propio inválido podía dejar la vista dependiente de un fallback interno. | Nombres accesibles, botones de selección y ocultación de resultados mientras la configuración carezca de validez. Playwright recorre cambio de modelo, JSON inválido/válido, controles, tabla y KV por capa. |
| Trazabilidad de catálogo en `scripts/verify-hf-configs.py:39,67,179` | Comparar solo campos no detecta un tensor renombrado o una dimensión errónea con el mismo total. | Descarga por revisión SHA, lectura por rangos y cotejo por nombre y dimensiones, offsets, dtypes, hashes y tamaños. `test_catalog_header_hashes_and_shapes_offline`. |
| Comparador L2 ambiguo en `validation/engines/compare.py:46,72,104`, `groups.py:9,48` | Dos grupos de 21 capas en Gemma 2; contar capas no identifica el grupo. Un entero fraccional en log se truncaba al parsear. | El comparador exige membresía y dtype en vLLM, y usa las celdas reportadas en llama.cpp cuando la asociación es única. Rechaza MLA sin layout identificado. Pruebas sintéticas de grupos, parser y piloto CPU real. |
| Dependencias de construcción y API en `apps/api/requirements.txt`, `apps/web/package-lock.json` | Auditorías iniciales identificaron avisos en Starlette, multipart, Vite y transitivas de npm. | FastAPI 0.165.2, Starlette 1.10.0, python-multipart 0.0.34 y Vite 8.4.1; se actualizaron transitivas del lock. Auditorías finales limpias para dependencias escaneadas. |
| Arranque y verificación operativa en `Dockerfile`, `scripts/validate-docker.sh` y `.github/workflows/` | El smoke original podía eliminar un contenedor con nombre fijo; un directorio estático vacío podía ocultar el mensaje de API local. El despliegue manual no dependía de CI. | Contenedor efímero con puerto automático, montaje solo con índice compilado, y workflow manual condicionado a CI en main. Smoke y navegador pasan en Uvicorn; build Docker bloqueado por socket. |

La superficie activa auditada incluye health, capacidad, estimador del artículo, atención, arquitectura, las dos rutas pedagógicas, archivos estáticos y las vistas de navegación, aprendizaje, planificador, caché y método. Se ejecutaron también los tests heredados existentes. Los adaptadores de modelos, experimentos mutables y otras rutas opcionales permanecen fuera de la configuración pública. Cobertura de ejecución de esas rutas optativas y una auditoría exhaustiva de sus dependencias quedan fuera del dictamen público de V3.

## Pruebas y trazas

| Comprobación | Comando o evidencia | Resultado |
|---|---|---|
| Línea base Python RC1 | `PYTHONPATH=apps/api python -m pytest apps/api/tests -q`, [log](../evidence/v3/baseline-python.log) | 166 pruebas aprobadas, con Hypothesis |
| Suite Python V3 y focalizada | [suite](../evidence/v3/python.log), [propiedades/adversarial](../evidence/v3/property-adversarial.log) | 188 aprobadas; 49 en ejecución focalizada. Deprecación de TestClient/httpx en las suites |
| npm ci, TypeScript, paridad, Vite y laboratorios | `npm ci` y `npm run check`, [log](../evidence/v3/web-node22.log) | 103 casos de paridad, 18 malformados TS y 15 laboratorios verificados |
| HTTP y Playwright | `bash scripts/validate-browser.sh`, [log](../evidence/v3/browser-final.log) | Bundle estático, health, contratos; cuatro áreas, 15 laboratorios y 33 controles por viewport; escritorio y Pixel 7 emulado |
| Preservación | `python scripts/verify-preservation-v3.py --rc1-zip <archivo>`, [log](../evidence/v3/preservation.log) | 42 archivos idénticos al ZIP, incluidos 36 hashes previos |
| Seguridad de dependencias | [npm audit](../evidence/v3/npm-audit-final.json), [pip-audit](../evidence/v3/pip-audit-final.json) y [pip check](../evidence/v3/pip-check.log) | Sin avisos conocidos en el snapshot consultado; adaptadores opcionales y capas de imagen excluidos |
| Docker | `bash scripts/validate-docker.sh`, [daemon](../evidence/v3/docker-daemon.log), [build](../evidence/v3/docker-build.log) | El daemon no puede abrir socket Unix. El CLI alcanzó el comando build pero no pudo conectar; build y runtime sin certificar |
| Space público | [smoke](../evidence/v3/public-space.log) | Responde `1.1.0-dev`; V3 pendiente de publicar y verificar |
| NVML | [sonda](../evidence/v3/nvml-probe.log) | Biblioteca/controlador NVML no disponible para L3 |

## Catálogo de checkpoints

| Modelo | Elementos contrastados | Licencia publicada |
|---|---:|---|
| Qwen2.5 0.5B Instruct | 494 032 768 | Apache-2.0 |
| Qwen2.5 1.5B Instruct | 1 543 714 304 | Apache-2.0 |
| Mistral 7B Instruct v0.3 | 7 248 023 552 | Apache-2.0 |
| Qwen2.5 7B Instruct | 7 615 616 512 | Apache-2.0 |
| Qwen3 8B | 8 190 735 360 | Apache-2.0 |
| DeepSeek-V2-Lite-Chat | 15 706 484 224 | DeepSeek |
| Llama 3.2 1B/3B, Llama 3.1 8B, Gemma 2 9B y Gemma 3 12B | HTTP 401 al resolver el config original | Véase manifest con revisión fijada |

Hay 18 cabeceras en seis modelos. Se cotejó cada nombre y forma y se registraron sus dtypes, bytes de payload, hashes de cabecera, SHA-256 LFS y tamaños remotos. La lectura por rangos no descargó los pesos SafeTensors. La licencia publicada y la referencia inmutable figuran en `models/manifest.json`. El GGUF del piloto se descargó completo y coincide con su SHA-256 publicado. Los bytes nominales del planificador no son inventario físico de un runtime ni tamaño de los correspondientes GGUF.

## Criterios y limitaciones pendientes

| Componente | Dictamen | Alcance o condición de cierre |
|---|---|---|
| Plataforma docente en CPU | GO | Verificada en Chromium local y API con bundle estático |
| L0 de geometrías soportadas y paridad | GO | Escenarios nominales y dependencias del motor declaradas. El respaldo del catálogo se muestra por entrada |
| Catálogo público accesible | GO para las seis revisiones verificadas | Exactitud de shapes, elementos y bytes de payload por dtype |
| Catálogo completo y torres de visión | NO-GO | Cinco checkpoints requieren autorización, y el contador de Gemma 3 cubre solo su componente de texto |
| L1 del artículo | GO de preservación | Hashes verificados; se conservó el perfil original |
| L2 llama.cpp CPU homogéneo | GO de piloto | Qwen2.5 0.5B GGUF Q4_K_M, cache FP16, 24 capas, 512 celdas, 6.00 MiB en L0 y log L2 |
| L2 por grupos MLA/SWA y vLLM real | NO-GO de evidencia | Adaptadores con casos sintéticos. Se requiere un motor real y layout directamente identificable |
| L3 con NVML | NO-GO de evidencia | Captura y tests de contrato disponibles. Sin muestras GPU |
| Imagen Docker y despliegue HF | NO-GO operativo | Requiere build y smoke en un runner Docker, revisión previa a merge y validación pública de V3 |
| Campaña confirmatoria y publicación científica | NO-GO | Cerrar procedencia, compatibilidad y validación por motores/GPU con protocolo independiente antes de iniciar campaña |

El piloto llama.cpp fue de diagnóstico y conserva `manifest.json`, log y CSV. El reporte L2 está condicionado a **las celdas reportadas** y a la precisión del log. No se extrapola esa coincidencia a rendimiento ni asignación física. Las ventanas NVML del arnés, cuando se ejecuten, representan fases observadas desde el cliente y requieren reportar intervalos de muestreo.
