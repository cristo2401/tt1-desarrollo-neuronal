# GALAXY.3 Compatibilidad funcional aprendida

Estado: **implementación V1 y campaña exploratoria completadas**, 15 de octubre de 2026.
La planificación fue autorizada posteriormente para implementación. Las cuatro cohortes tienen
`completed.json`; no hay entrenamiento ni autoarranque activos.

El [informe de resultados](./RESULTS_V1.md) y la [ficha del modelo](./MODEL_CARD.md) separan el
pase exploratorio de los límites pendientes. La selección con comprobación gana 1,187 pp frente
al baseline fijado, pero no supera concluyentemente a uniforme, perjudica retención y su primera
recomendación aislada es negativa. **No se habilita compatibilidad autónoma ni GALAXY.4.**

La fase estudia si podemos anticipar qué aporta una pieza existente al insertarla en un
receptor y contexto determinados, con predicciones separadas de beneficio, perjuicio e
incertidumbre. Parte del atlas de GALAXY.2 R1.4-R2 y conserva la física certificada de GALAXY.1-R2.

El [plan completo](./PLAN.md) fija el alcance, la ampliación cruzada de datos, los modelos de
referencia, las particiones, la evaluación prospectiva y los criterios de avance. La apertura
es exploratoria: no declara cumplidos los gates históricos pendientes de GALAXY.2.

El [protocolo ejecutable](./PROTOCOL.md) registra las decisiones anteriores a nuevos resultados:
tres folds genealógicos conservadores, 288 contextos de desarrollo, 24 repeticiones de ruido,
768 contextos reservados y 96 de ambigüedad. Se mantiene el entorno Mamba `ml-repro-pytorch`.
La evaluación técnica eligió CPU para estos modelos pequeños; hasta doce procesos y reserva
de memoria. No se ha cerrado ningún servicio.

## Ejecución y reanudación

Desde esta carpeta, ejecutar en orden; repetir la misma etapa reanuda los trabajos pendientes:

```bash
./run.sh development --workers 12 --device cpu
./run.sh learn
./run.sh reserved --workers 12 --device cpu
./run.sh ambiguity --workers 12 --device cpu
./run.sh review
```

Cada etapa de experimentos limita su sesión a dos horas y conserva checkpoints cada 16 pasos;
las MLP guardan cada época. `Ctrl+C` detiene nuevos trabajos y deja terminar los que están activos.
No hay autoarranque. Los modelos locales serializados deben proceder sólo de esta campaña.
No editar los archivos incluidos en `implementation_freeze.json` o `reserved_freeze.json`:
las revisiones futuras requieren un protocolo y artefactos separados.

Comprobación final: 113 tests conjuntos aprobados, incluidos los de GALAXY.2, R1.4-R2 y la
[interfaz de consulta](./interface/README.md). Se completaron 1.176 contextos nuevos.
`diagnostics/analyze.py` contiene diagnósticos secundarios sellados antes de la reserva;
`postrun_audit.py` y `operational_costs.py` son auditorías posteriores sin reajustar modelos.
El análisis primario y sus artefactos siguen inmutables.

GALAXY.3.5 mantiene separada la hipótesis de atención relacional y refinamiento. GALAXY.4
producirá parches; GALAXY.5 estudiará el desarrollo continuo y la homeostasis.
