# Attention AI Lab RC3 · Comparación y evidencia

**Fecha** 8 de diciembre de 2026.

## Dictamen sobre los dos insumos

El ZIP RC2 es una evolución comprobable de la RC anterior para uso cotidiano. Recupera el planificador como portada con Qwen2.5 7B, distingue los límites de contexto conocidos y desconocidos, conserva 15 laboratorios y añade pruebas metamórficas e integración con una instantánea filtrada para Hugging Face. Conserva las cifras del piloto L2 de llama.cpp. Su nueva contabilidad y presentación conservan la distinción entre una estimación analítica y la capacidad validada en un motor.

El parche anuncia el commit `d380b0a5` y afecta 26 archivos. Se aplicó en reversa y luego hacia delante sobre una copia extraída del ZIP, con verificación del índice. Esto contrasta el contenido de los archivos modificados y conserva el ZIP como base. El repositorio público consultado seguía con `ccdb91fd2f` en `main`. Los hashes de los insumos se guardan en [inputs.sha256](../evidence/v3-rc3/inputs.sha256).

| Punto | Resultado en RC3 |
|---|---|
| Mapas de atención reales | Dos forwards en CPU de Qwen2.5 0.5B Instruct con la revisión y los cuatro SHA-256 fijados. Se distribuyen 672 matrices, 24 capas × 14 cabeceras Q × 2 secuencias, con selector de las tres dimensiones. Las celdas futuras son cero y las filas suman uno dentro de la tolerancia de FP32. La segunda captura fue idéntica byte a byte. |
| Núcleo Python | `attentionlab-core` se construye como wheel que contiene el cálculo L0 compartido con la API. Se instaló y probó en un entorno limpio sin FastAPI ni dependencias externas. Las pruebas de paridad de la interfaz siguen usando el mismo cálculo de referencia. |
| Reproducción desde ZIP | El script nuevo `scripts/reproduce-paper-portable.sh` prepara un directorio nuevo, genera las 71 configuraciones y compara los cuatro resultados con el verificador histórico. La equivalencia byte a byte pasó. Los 42 archivos protegidos conservan sus hashes, incluido el script histórico. |
| Instantánea HF | RC2 utilizaba `delete_patterns=["*"]`; el upload podía retirar cualquier archivo remoto fuera de su lista. RC3 prepara un directorio de 70 archivos y conserva los excluidos del repositorio remoto. El commit de carga usa un padre fijado; el smoke verifica tanto la versión como el SHA de origen. Se compiló y sirvió la instantánea con Node 22.16 y Python 3.12. |
| Docker y Space público | El intento real de `docker build` fue bloqueado antes de compilar al conectar con el socket Unix del daemon. El Space público respondió con `1.1.0-dev`. La imagen y el despliegue RC3 requieren un runner Docker habilitado y ejecución autorizada del workflow. |

La captura real es evidencia de dos ejecuciones del modelo, separada de los 15 ejemplos pedagógicos y de la validación experimental de memoria. El piloto llama.cpp de RC1/RC2 conserva su alcance. vLLM real, mediciones NVML y los cinco checkpoints con acceso restringido quedan pendientes.

## Registro de verificación

| Comprobación | Evidencia |
|---|---|
| Backend, propiedades y regresiones | 212 pruebas aprobadas. Una advertencia de deprecación de TestClient. [Log Python](../evidence/v3-rc3/python.log) |
| Frontend | TypeScript, Vite, paridad en 103 casos, 18 entradas adversariales TS y 15 laboratorios. [Log web](../evidence/v3-rc3/web.log) |
| Instantánea | Los 70 archivos se prepararon con un identificador de revisión de prueba para validar el marcador. [Listado](../evidence/v3-rc3/space-snapshot.log) · [Build Node 22](../evidence/v3-rc3/stage-build.log) · [HTTP](../evidence/v3-rc3/stage-smoke.log) · [Escritorio y móvil](../evidence/v3-rc3/stage-browser.log) |
| Atención | [Protocolo](../validation/attention/README.md) · [Captura repetida](../evidence/v3-rc3/capture-repeat.log) |
| Reproducción | [71 configuraciones y cuatro verificaciones](../evidence/v3-rc3/reproduction.log) |
| Core aislado | [Construcción](../evidence/v3-rc3/wheel.log) · [Instalación y cálculo en limpio](../evidence/v3-rc3/wheel-smoke.log) |
| Despliegue | [Error del daemon](../evidence/v3-rc3/docker-daemon.log) · [Intento Docker build](../evidence/v3-rc3/docker-build.log) · [Space público](../evidence/v3-rc3/public-space.log) |

## Paquete Python

Construye desde el código con `python -m pip wheel --no-deps ./apps/api -w dist`. Instala la wheel con `python -m pip install attentionlab_core-3.0.0rc3-py3-none-any.whl`. La versión `3.0.0rc3` usa la convención de versiones preliminares de Python. No requiere Torch, Transformers ni FastAPI.

```python
from attentionlab_core import CapacityQuery, plan, spec_from_hf_config

config = {
    "model_type": "llama", "num_hidden_layers": 2,
    "hidden_size": 64, "intermediate_size": 128,
    "num_attention_heads": 4, "num_key_value_heads": 2,
    "vocab_size": 128, "max_position_embeddings": 1024,
}
result = plan(spec_from_hf_config(config), CapacityQuery(context_length=512))
print(result.to_dict())
```
