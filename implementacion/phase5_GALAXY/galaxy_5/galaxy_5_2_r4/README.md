# GALAXY.5.2-R4 · Diagnóstico espacial

Se completó el 29 de noviembre de 2026 sobre los checkpoints de [R3](../galaxy_5_2_r3/README.md). La mayor pérdida apareció al comprimir las posiciones en el estado escrito. Cinco de las diez ramas GRID instaladas perdieron toda distinción entre los gemelos tras un distractor. [Informe](RESULTS.md) · [Figura](analysis/diagnostico.png)

## Qué se ejecutó

- **Ensayo principal.** Trayectoria temporal en los 24 organismos GRID y 24 de referencia SET, controles GRU y sin rama, e intervenciones emparejadas en 288 piezas GRID. [Protocolo fijado](PROTOCOL.md) · [Resultados numéricos](artifacts/summary.json)
- **Medición adicional.** Captura física antes y después de la reducción interna de escritura, con episodios propios. [Pregunta y alcance](WRITE_SITE.md) · [Resultados](write_artifacts/summary.json)

## Reproducción y verificación

Desde la raíz del workspace TT1, el lanzador usa el entorno Mamba `ml-repro-pytorch`. Las cuatro operaciones se pueden ejecutar en este orden.

```bash
R4=phase5_GALAXY/galaxy_5/galaxy_5_2_r4
bash "$R4/run.sh" -m pytest -q -p no:cacheprovider test_spatial.py
bash "$R4/run.sh" campaign.py --device cuda
bash "$R4/run.sh" write_site.py
bash "$R4/run.sh" verify_report.py
```

Con las entregas presentes, los ejecutores verifican sus hashes. En una campaña incompleta continúan por receptor, conservando los lectores y las elecciones de calibración. Se necesita el manifiesto de R3 y sus archivos en las rutas registradas. Los programas, selecciones y parámetros del organismo proceden de la entrega anterior. R4 ajusta lectores diagnósticos y escribe únicamente en su propia carpeta.

La auditoría final contrasta las elecciones con los datos de calibración, comprueba mediante hashes que los paneles generan datos distintos, verifica los tiempos de sellado y vuelve a calcular la pérdida inicial a partir de los conteos por receptor. [Verificación](analysis/verification.json)
