# Alcance de la versión estable

El planificador proporciona contabilidad L0 de pesos y KV cache; las cotas lógicas no garantizan capacidad física. Los presets GPU son presupuestos nominales editables: introducir el valor disponible en GiB, obtenido del motor o dispositivo, y declarar la fracción y reserva sin doble descuento. L2 y L3 no están certificados para todo el catálogo; las entradas restringidas permanecen sin verificar.

## Preservación científica

`data/paper-kv-results/` es la referencia de la reproducción portátil. `paper/data/` contiene la instantánea histórica del manuscrito; ambas se conservan byte a byte, incluso si los finales de línea difieren. No normalizar los archivos históricos: se romperían los hashes publicados. `scripts/verify-preservation-v3.py` comprueba la integridad.

Para regenerar las 71 configuraciones sin definir PYTHONPATH:

```bash
python scripts/generate-paper-results.py --help
python scripts/generate-paper-results.py --output-dir /tmp/attentionlab-results
python scripts/verify-paper-reproduction.py --candidate-dir /tmp/attentionlab-results --canonical-dir data/paper-kv-results
```

El registro `evidence/v3/public-space.log` es evidencia histórica de un Space que servía 1.1.0-dev; no certifica ni invalida el despliegue actual. El estado vigente se determina mediante CI y `scripts/validate-hf-space.sh` contra el SHA publicado.
