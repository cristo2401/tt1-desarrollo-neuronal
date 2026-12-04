# GALAXY.4.6-R3 — Adaptar el selector a la fábrica enriquecida

## Decisión

R2 mejoró la fábrica espacial, pero el selector R1 congelado perdió 7,65 puntos frente a SHORT en esa fábrica. Esta revisión estudia la selección, no abre GALAXY.5 ni modifica los resultados anteriores. La fábrica conserva constructor, primitivas, descriptores y archivo de R2; se añade un filtro estructural previo, ciego a resultados, para separar programas entre conjuntos.

## Recorrido

1. Pruebas técnicas, aislamiento, reanudación y presupuesto antes de generar evidencia.
2. Datos nuevos: 128 contextos de entrenamiento, 64 de calibración y 96 de evaluación; mitad memoria episódica SET y mitad GRID_MULTISCALE. Sin reciclar las reservas históricas.
3. Comparar SHORT, los dos selectores R1 congelados, reentrenamiento con arquitectura idéntica, regresión residual enriquecida y ridge residual. El reentrenamiento igualado separa cambio de datos de cambio de arquitectura.
4. Elegir en calibración un controlador por familia, con posibilidad de abstención y vuelta a SHORT. Congelar la regla antes de generar evaluación.
5. Evaluar todos los candidatos como contrafactuales, mantener decisiones previas a los resultados largos y abrir el panel externo sólo desde el auditor.
6. Informar precisión B, daño A, memoria causal, tamaño, cómputo, cobertura, regret frente al oráculo finito y variación entre contextos. No convertir memoria de B en evidencia de conservación de A.

La referencia conceptual para desacuerdo entre modelos es [Deep Ensembles](https://arxiv.org/abs/1612.01474); para abstención, [SelectiveNet](https://arxiv.org/abs/1901.09192). Aquí implementamos una regla calibrada simple, no esos algoritmos completos ni una garantía probabilística de seguridad.

El protocolo adjunto queda fijado antes del entrenamiento científico. Toda modificación posterior se documentará como desviación o nueva revisión; los resultados de evaluación no permitirán reajustar esta campaña.
