# Paper 1 — revisión editorial 4 (borrador)

**No enviar ni publicar esta revisión todavía.** Es una copia editorial de trabajo de `paper/lara_avila.tex`, no una revisión científica sellada ni un nuevo resultado experimental.

- Artefacto científico original: [`paper-2026-revision-3`](https://github.com/kapumota/attentionlab-platform/tree/ccdb91fd2fb068beda7a714f1cca98bad36e9fda).
- Software base del artículo: [`v1.2.0`](https://github.com/kapumota/attentionlab-platform/tree/5e24e362302a14f8d8d3d77e56e9f964c2037ae1).
- Plataforma estable posterior: [`v3.0.0`](https://github.com/kapumota/attentionlab-platform/tree/f8483851638964e6af48e539dca8783ca0535dd0).

Se conservan intactos `paper/`, `data/`, `docs/paper-revision-2026/`, los hashes y las etiquetas originales. Se reutilizan las figuras numéricas históricas por ruta relativa. No se requiere Zenodo ni recrear los Releases históricos para acceder a los commits.

## Declaración de asistencia mediante IA (pendiente)

La atribución a Codex identificada en el PR 24 del repositorio de origen corresponde al commit `beac9deb153006b58b685ada1f9fd9b439859ce3` del 11 de diciembre de 2026, posterior al artefacto científico fijado el 23 de septiembre de 2026. Esta evidencia no demuestra la ausencia de otras formas de asistencia en el trabajo original. El autor debe confirmar las herramientas utilizadas, tareas asistidas y verificaciones realizadas en cada fase. No cambiar autores ni etiquetas históricas para resolver esta declaración.

## Compilar desde la raíz del repositorio

```bash
cd paper-revisions/paper-1-r4
BSTINPUTS="../../paper:${BSTINPUTS:-}" latexmk -pdf -halt-on-error -interaction=nonstopmode lara_avila.tex
```

Se requiere TeX Live, BibTeX y las dependencias de la plantilla original. La bibliografía usa el estilo IEEEtran de `paper/`; los PNG históricos se leen desde `paper/figures/`.

## Correcciones científicas de esta revisión

- El proxy $2r$ representa estados latentes K/V separados; no modela MLA real. Se preservan ecuaciones, CSV y resultados originales.
- Se explicitan $d_h$, $d=h_q d_h$, la dimensión por estado y los supuestos de uniformidad y divisibilidad.
- Se distinguen GB decimales y GiB; los presupuestos no son capacidades nominales de GPU.
- Se justifica el uso de ventanas SWA de 4096 y 8192 tokens en escenarios distintos.
- La tabla de escenarios presenta explícitamente los parámetros de GQA y SWA.
- Se delimita la implementación histórica respecto a la plataforma 3.0.0.
- Se actualizan Pope et al. (MLSys 2023) y Duanmu et al. (COLM 2024) a las versiones publicadas. Los enlaces de Chen et al. y Gokhale et al. de ACL Anthology se contrastaron con su ficha bibliográfica. Las demás referencias no verificadas se conservan sin atribuirles una publicación arbitrada no comprobada.

## Pendientes antes del envío

- Confirmar la declaración de asistencia mediante IA durante la investigación original y la revisión actual, indicando herramientas, funciones y verificaciones realmente realizadas. Ajustar texto y figura de forma coherente.
- Revisar visualmente el PDF final y las advertencias de maquetación.
- Completar la comprobación de las referencias restantes y la política editorial de la revista.
- Crear una etiqueta nueva solo cuando la revisión esté aprobada.

### Estado editorial

Esta revisión se conserva como antecedente documental.
La versión corregida para la EPG se encuentra en
../paper-1-epg-correction/.
