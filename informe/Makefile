SHELL := /bin/bash
.PHONY: all pdf clean pendientes check zip

all: pdf

# Usa el motor ya instalado. Tectonic resuelve BibTeX automáticamente.
pdf:
	@mkdir -p build output/pdf
	@if command -v tectonic >/dev/null 2>&1; then \
		tectonic --keep-logs --keep-intermediates --synctex --outdir build main.tex; \
	elif command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build main.tex; \
	else \
		echo 'Falta Tectonic o latexmk con una distribución LaTeX. También puedes compilar main.tex en Overleaf.' >&2; \
		exit 1; \
	fi
	cp build/main.pdf output/pdf/entrega_parcial_inf396.pdf

pendientes:
	@rg -n '\\pendiente\{|\\notaeditorial\{' config/metadatos.tex componentes secciones || test $$? -eq 1

# Revisión editorial, no ejecuta experimentos ni requiere el entorno de ML.
check: pdf
	@python3 scripts/revisar_pdf.py

zip:
	@python3 scripts/empaquetar.py

# Sólo elimina auxiliares dentro de build; conserva el PDF y los fuentes.
clean:
	rm -rf build
