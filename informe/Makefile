SHELL := /bin/bash
.PHONY: all final verificar-final pdf clean pendientes check zip

all: final

# Compila el informe final con las figuras vectoriales incluidas en Git.
final:
	@mkdir -p build/final
	@cd final && export SOURCE_DATE_EPOCH=1796385600 FORCE_SOURCE_DATE=1 && \
	if command -v tectonic >/dev/null 2>&1; then \
		tectonic --keep-logs --keep-intermediates --outdir ../build/final main.tex; \
	elif command -v latexmk >/dev/null 2>&1; then \
		latexmk -xelatex -interaction=nonstopmode -halt-on-error -file-line-error -outdir=../build/final main.tex; \
	else \
		echo 'Instala Tectonic o latexmk con XeLaTeX y BibTeX.' >&2; exit 1; \
	fi
	@cp build/final/main.pdf informe_final_inf396.pdf.tmp && mv informe_final_inf396.pdf.tmp informe_final_inf396.pdf

verificar-final: final
	@pdfinfo informe_final_inf396.pdf >/dev/null
	@test -s build/final/main.bbl && test -s build/final/main.blg && test -s build/final/main.log
	@if grep -Ei 'Citation .* undefined|Reference .* undefined|undefined (references|citations)|Missing character:|^Overfull|^Warning--' build/final/main.log build/final/main.blg; then exit 1; fi
	@echo 'PDF final, bibliografía y referencias verificados.'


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
