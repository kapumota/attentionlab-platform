# Reglas del proyecto

Estas reglas aplican a cualquier persona que modifique el repositorio.

## Pregunta central

El producto responde una pregunta: ¿cabe el modelo X, con contexto T y N conversaciones simultáneas, en la GPU Y? Si no cabe, ¿cuál es el máximo de T o de N? La portada del Space es esa pregunta. Los laboratorios son material de apoyo y no deben desplazarla.

## Regla de procedencia

1. Ningún número llega a la interfaz o a la API sin `validation_level` (L0, L1, L2 o L3) y una fuente.
2. Prohibido introducir proxies, heurísticas o constantes sin cita o medición. Si algo no se puede calcular ni medir, se declara en `not_modeled` y no se muestra como número.
3. Prohibido mostrar datos aleatorios o sintéticos como si vinieran de un modelo. Un ejemplo didáctico debe poder calcularse a mano y decirlo explícitamente.
4. Un resultado L2 que usa magnitudes reportadas por el motor como entrada (por ejemplo, las celdas de llama.cpp) solo valida lo que no tomó del motor. Dilo en la nota.
5. Un modelo del catálogo sin `config.json` original verificado se muestra como "sin verificar" y no puede ser el modelo por defecto.

## Terminología

Usar «cabecera de atención» (attention head), «cabecera Q» y «cabecera KV» en la documentación, los laboratorios y la interfaz en español. Mantener los nombres técnicos en inglés en identificadores de código, configuraciones, contratos y fórmulas cuando corresponda. Para los encabezados de archivos SafeTensors, usar «encabezado de archivo», no «cabecera de atención». Conservar sin cambios los registros históricos y los artefactos científicos protegidos, incluso si contienen terminología anterior.

## Fuentes de verdad

- Cálculo: `apps/api/attentionlab_core/` (paquete `attentionlab-core`, Python puro sin dependencias). `apps/api/app/core/capacity.py` y `model_spec.py` solo reexportan por compatibilidad; no agregues lógica ahí. `apps/web/src/capacity/core.ts` es una copia verificada por `npm run parity`.
- Catálogo: `apps/api/app/core/catalog.py`. Tras editarlo, ejecutar `PYTHONPATH=apps/api python scripts/export-model-catalog.py`.
- Versión: `apps/api/app/version.py` es la referencia; los manifiestos npm y Docker Compose deben coincidir. El frontend lee su versión del manifiesto web. `apps/api/pyproject.toml` debe declarar la misma versión en formato PEP 440 (por ejemplo `3.0.0-rc6` se escribe `3.0.0rc6`); una prueba lo verifica.
- Atención real: `apps/web/src/data/real-attention.json`, generado solo con `validation/attention/capture.py` sobre el checkpoint fijado. No se edita a mano.

## Dependencias

- Python se instala solo desde `apps/api/requirements.lock` y `requirements-dev.lock`, con `--require-hashes`. Para cambiar una versión, edita `requirements.txt` o `requirements-dev.txt` y ejecuta `make lock`.
- Las imágenes base del Dockerfile se fijan por digest con `make pin-docker`. CI falla si no lo están.
- Los motores de validación están fijados en `validation/MOTORES.md` y `validation/requirements-vllm.txt`.

## Superficie pública

La API expone solo `/api/health`, `/api/capacity/catalog`, `/api/capacity/plan` y `/api/llm/estimate`. Una prueba lo verifica. No reintroducir módulos con datos sintéticos (RAG por hash, MLLM aleatorio, agentes con trazas fijas, simulador de atención aleatorio); se eliminaron en la 3.0.0-rc5.

## Artículo

Los archivos de `paper/`, `data/`, `docs/paper-revision-2026/` y los scripts de reproducción están protegidos por `scripts/verify-preservation-v3.py`. No se modifican. Las revisiones editoriales nuevas se preparan en `paper-revisions/`, sin modificar los artefactos originales ni sus etiquetas. Cada revisión debe declarar su procedencia, alcance y estado editorial.

## Mantenimiento controlado

El software estable se mantiene mediante cambios pequeños, revisados por el responsable del repositorio. La auditoría mensual de seguridad (`security-audit.yml`) consulta vulnerabilidades de las dependencias fijadas, sin actualizar paquetes, escribir en el repositorio ni abrir ramas o PR. Una alerta requiere revisión y, si procede, un parche validado. Conservar las alertas de seguridad del proveedor. En repositorios públicos, GitHub puede desactivar los workflows programados tras 60 días de inactividad. Mantener Dependabot alerts activado sin habilitar actualizaciones automáticas ni PR de Dependabot. Comprobar mensualmente (y antes de cada publicación) que la auditoría sigue habilitada y que su última ejecución fue correcta; si se ha desactivado, reactivarla desde Actions y ejecutarla manualmente. Referencia: https://docs.github.com/en/actions/how-tos/manage-workflow-runs/disable-and-enable-workflows.

Las campañas L2/L3 se desarrollan con sus propios protocolos, versiones de motores y evidencias. Los cambios en instrumentos de medición o plataforma requieren pruebas y trazabilidad; los resultados anteriores no se sobrescriben.

El perfil CPU canónico permanece en `paper/profile_pytorch_memory.py`; la entrada de la raíz delega en ese archivo y escribe por defecto en `validation/results/`. Usar `--output` para nuevas salidas fuera de los datos históricos.

## Antes de entregar

```bash
PYTHONPATH=apps/api python -m pytest apps/api/tests -q
python scripts/verify-preservation-v3.py
npm --prefix apps/web run check
bash scripts/validate-browser.sh
python scripts/deploy-hf-space.py --dry-run
bash scripts/reproduce-paper-portable.sh
```

## Despliegue

El Space se actualiza solo con el workflow "Sync to Hugging Face Space". Sube una instantánea sin binarios y poda únicamente `apps/` y `models/` del Space, para que no queden archivos de versiones anteriores dentro de la imagen.

## Seguridad y validación

Mantener los límites de solicitudes, las pruebas de entradas inválidas y KaTeX con `trust: false`. No registrar credenciales ni incorporarlas a la imagen. Usar solo los secretos del entorno de producción en el flujo autorizado.
Verificar la imagen completa y la instantánea por separado. La copia local admite un SHA nulo. En despliegue se exige el SHA completo de la revisión validada y navegación real en escritorio y móvil.
