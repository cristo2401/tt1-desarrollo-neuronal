# Informe parcial de INF396

El PDF corresponde al corte del 24 de octubre de 2026. Las pruebas posteriores de arena y poda se documentan en las carpetas de experimentos. El informe final del curso queda pendiente de redacción y entrega.

Para compilar estos mismos fuentes con Tectonic, desde la raíz del repositorio:

```bash
mkdir -p informe/build
(cd informe && tectonic --outdir build main.tex)
```

Con GNU Make, Python y Poppler, `make -C informe check` compila el documento y comprueba su extensión y sus referencias. Para generar un ZIP con las fuentes, ejecuta `make -C informe zip`. El archivo queda en `informe/output/latex_inf396.zip`.

[Leer el informe parcial](entrega_parcial_inf396.pdf) · [Archivo principal](main.tex) · [Bibliografía](bibliografia/referencias.bib)
