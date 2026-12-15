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

## Pendientes de esta revisión

- Confirmar y cerrar la declaración de IA en texto, figura y leyenda.
- Evaluar y corregir la nomenclatura del proxy latente, las dimensiones, unidades y ventanas SWA sin alterar resultados históricos.
- Comprobar referencias y compilar el PDF definitivo.
- Crear una etiqueta nueva solo cuando la revisión esté aprobada.
