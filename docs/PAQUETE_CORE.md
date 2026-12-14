# Paquete attentionlab-core

Núcleo del planificador en Python puro, sin dependencias. La API y el frontend lo usan como fuente de verdad (el frontend mediante una copia TypeScript verificada por paridad).

## Construir e instalar

```bash
bash scripts/validate-wheel.sh dist
python -m pip install dist/attentionlab_core-*.whl
```

La versión del paquete sigue la de la aplicación en formato PEP 440 (por ejemplo, `3.0.0-rc6` se publica como `3.0.0rc6`). Requiere Python 3.10 o superior.

## Uso

```python
import json
from attentionlab_core import CapacityQuery, plan, spec_from_hf_config

config = json.load(open("config.json"))          # config.json de Hugging Face
spec = spec_from_hf_config(config)
result = plan(spec, CapacityQuery(context_length=32768, vram_gib=16, weight_dtype="int4_g128"))
print(result.verdict)
print(result.weights_gib.value, result.kv_gib.value, result.max_concurrency_at_context)
```

Cada magnitud trae `validation_level` y `source`. Lo que no se modela aparece en `result.not_modeled`. `fits` significa únicamente compatibilidad lógica (L0) bajo los supuestos y el límite de contexto declarados; no certifica ejecución física. `max_concurrency_at_context` y `max_context_at_concurrency` son cotas lógicas. La reserva cero no cuantifica memoria auxiliar. En Gemma 3 se contabiliza solo texto, no la torre de visión ni el proyector. El límite de contexto no se amplía automáticamente a partir de RoPE scaling. Para MLA, la referencia MHA hipotética usa `n_heads * (qk_nope_head_dim + qk_rope_head_dim + v_head_dim)` por capa y token.
