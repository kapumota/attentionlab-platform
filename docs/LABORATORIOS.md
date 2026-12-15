# Guía docente de Attention AI Lab V3

La app abre en Fundamentos matemáticos. Cada laboratorio conserva los parámetros de esa interacción mientras se trabaja en él. Cambiar de laboratorio restaura los valores predeterminados. Los valores numéricos de las tablas se redondean para la lectura. Los algoritmos calculan con precisión de número JavaScript antes de mostrar el resultado. El código de referencia utiliza pseudocódigo estilo Python o CUDA y nombres convencionales como `dot`, `mean` o `merge_adjacent`.

| Laboratorio | Resultado inicial o invariante | Actividad |
|---|---|---|
| Vectores y softmax | Suma de probabilidades 1 | Comparar puntajes con y sin desplazamiento de 1000 |
| Self-attention y cross-attention | La única clave causal de la primera consulta tiene peso 1 | Explicar por qué cross-attention admite una matriz rectangular |
| MHA, MQA, GQA, SWA y MLA | Para ocho tokens del ejemplo, GQA usa 512 valores, SWA 256 y MLA 320 | Variar las cabeceras KV y comparar los bytes con BF16 |
| RoPE | Producto escalar −0.5 con posiciones 0 y 1 | Desplazar ambas posiciones por igual |
| Transformer y normalización | LayerNorm de (0,2) se aproxima a (−1,1) | Examinar el residual con una entrada constante |
| MoE | Con x=2 y k=1 se activa el experto 0 | Cambiar signo y calcular el efecto sobre el router |
| Tokenización y generación | Una fusión transforma `aba` en `[ab,a]` | Separar longitud del prompt y pasos de generación |
| Prefill, decode y KV cache | Las páginas de prefill y los dos pasos son 1, 1 y 2 | Distinguir pares evaluados, tokens activos y slots paginados |
| Cuantización | La reconstrucción inicial tiene error cero | Reducir a dos bits y estimar el error de cada coordenada |
| FlashAttention | Softmax en línea y denso dan la misma salida redondeada | Justificar el factor de reescalado cuando cambia el máximo |
| CUDA | 63 hilos fuera del arreglo en el caso inicial | Separar lanes sin hilo de hilos protegidos por el guard |
| RAG | La consulta (1,0) recupera el documento (2,0) | Comparar el ranking al aumentar el peso de «memoria» |
| Multimodalidad | Imagen 32×32 con parches 16×16 produce cuatro tokens | Reducir a la mitad el tamaño de parche y calcular la nueva secuencia |
| Agentes y contratos | `add(3,2)` produce 5 con un paso disponible | Forzar argumentos inválidos y observar el presupuesto |
| Evaluación | Mejora inicial de un caso entre seis | Forzar un fallo y discutir el denominador |

## Uso en sesión

1. Resolver el ejemplo manual antes de mover controles.
2. Formular una predicción sobre un cambio observable y verificarla en la tabla.
3. Explicar si el resultado es una identidad matemática, una estimación de recursos, una propiedad de un motor o una medición.
4. Revisar el ejercicio y su fuente primaria. El archivo `apps/web/src/labs/curriculum.ts` contiene todas las definiciones y los cálculos. La prueba `apps/web/scripts/labs.test.ts` verifica los ejemplos manuales y los extremos de controles.

Los laboratorios de RAG y agentes usan recuperación léxica y una herramienta local pura. El de multimodalidad verifica formas y una proyección fija. El de CUDA cuenta hilos y lanes. El de FlashAttention evalúa el softmax por teselas. Sus valores se obtienen de operaciones explícitas sobre entradas presentadas al estudiante. El piloto de llama.cpp y los registros del artículo se conservan como evidencia distinta de los ejemplos.
