#!/usr/bin/env bash
# Compila la versión corregida del artículo.
set -euo pipefail
cd "$(dirname "$0")"
# Se incluye .bbl para compilar aun si no hay BibTeX instalado.
pdflatex -interaction=nonstopmode -halt-on-error -file-line-error lara_avila.tex
if command -v bibtex >/dev/null 2>&1; then
  bibtex lara_avila
elif [ -x /usr/bin/bibtex.original ]; then
  /usr/bin/bibtex.original lara_avila
else
  echo 'BibTeX no disponible: se usa lara_avila.bbl incluido en el paquete.'
fi
pdflatex -interaction=nonstopmode -halt-on-error -file-line-error lara_avila.tex
pdflatex -interaction=nonstopmode -halt-on-error -file-line-error lara_avila.tex
printf '
Generado: %s
' "$(pwd)/lara_avila.pdf"
