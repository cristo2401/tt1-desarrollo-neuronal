# GALAXY.2 R1.4 R2 Medición focalizada de piezas

Estado: implementación, pruebas técnicas, calibración, **864/864 contextos e interpretación
completados**. Véase el [informe científico](../../docs/R1_4_R2_RESULTS.md).
No se ha concedido un pase a GALAXY.3. No se exige resolver aquí el organismo continuo;
se exige medir las piezas, su contexto y sus efectos con controles interpretables.

Se conservan R1.3-P1 y la primera calibración R1.4. La
[enmienda de calibración](./CALIBRATION_AMENDMENT.md) explica por qué dañar sólo el readout no
resultó suficiente y por qué se ensayó una lesión del receptor completo sin rebajar umbrales.
La segunda calibración cumplió en 18/18 padres con 256 pasos y fracción de lesión 0,50.
El [protocolo](./PROTOCOL.md) y el código se congelaron antes de cada etapa científica.

## Qué implementa

- Controles con parámetros efectivamente usados y matching lógico exacto por parámetros o MAC.
- A previamente aprendida y lesionada con verificación en un panel separado.
- A→B→inferencia→retorno A, diagnóstico causal de estado y reparación en un brazo independiente.
- Scratch propio de candidato y NOOP, sin confundir historia previa con igualdad de cómputo total.
- Campeones y muestra uniforme de cortos no promovidos de MAP, caminata y uniforme.
- Atlas de etiquetas con programa, contexto, costes, efectos, rechazos, propensión y procedencia.
- Checkpoints completos cada 16 pasos y validación al reanudar; sin reemplazar fallos por éxitos.

## Ejecutar o reanudar

Desde `implementacion/phase5_GALAXY/galaxy_2`, usar el entorno Mamba existente.
La misma orden reanuda padres, referencias y contextos ya comprometidos; no inicia búsqueda nueva:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=revisions/r1_4_r2:vendor/r2_core/neurodev_galaxy1_core-0.2.0-py3-none-any.whl:src \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
mamba run -n ml-repro-pytorch python -m galaxy2_r14.cli run \
  --output artifacts/r1_4_r2_focal \
  --calibration artifacts/r1_4_r2_development \
  --workers 12 --device cpu --max-seconds 7200
```

La orden exige calibración aprobada y catálogo congelado. No ejecutar `prepare` sobre un catálogo
existente. Si una sesión se interrumpe se conserva el progreso; un fallo numérico del candidato se
registra sin reemplazo, mientras un fallo del control o de integridad requiere inspección.
No se configura autoarranque ni se cierran servicios ajenos. Máximo dos horas por sesión,
reserva de 12 GiB RAM y 30 GiB de disco.

Las pruebas técnicas se ejecutan con el mismo PYTHONPATH y `python -m pytest -q tests
revisions/r1_4_r2/tests`. El estudio principal no forma parte de esa suite.

## Artefactos

- [Catálogo de programas](../../artifacts/r1_4_r2_focal/catalog.json).
- [Calibración](../../artifacts/r1_4_r2_development/calibration.json).
- [Estado de la ejecución](../../artifacts/r1_4_r2_focal/live_status.json).
- Validación técnica (`../../artifacts/r1_4_r2_validation/tests_final.xml`, archivo histórico).
- [Análisis principal](../../artifacts/r1_4_r2_focal/analysis.json).
- Atlas contextual (`../../artifacts/r1_4_r2_focal/context_atlas.json`, archivo histórico).
- [Auditoría y diagnóstico posterior](../../artifacts/r1_4_r2_validation/scientific_review_final.json).

El análisis y el atlas están publicados y su igualdad fue verificada al recalcularlos. Los
144 padres dominan A y las 144 lesiones son informativas; no hubo rechazos numéricos. Pasaron
98 pruebas técnicas y una prueba CUDA se omitió en CPU. La precisión, el uso causal del estado,
la conservación y la reparación tienen conclusiones distintas: véase el informe antes de
interpretar el atlas como un pase de fase.
