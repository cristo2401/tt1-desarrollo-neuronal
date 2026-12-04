# GALAXY.2 R1.3 P1 validación y continuación

Fecha: 15 de octubre de 2026.

La recuperación conserva los 209 linajes completos de la ejecución original y sus checkpoints.
El linaje 207 que interrumpió la campaña completó su ejecución corregida en 135,88 segundos,
recuperando los entrenamientos disponibles. La continuación se inició con doce trabajadores CPU
en el entorno Mamba `ml-repro-pytorch`, mediante `galaxy2-r13-p1-discovery-20261015.service`.

## Pruebas realizadas

La suite completa aprobó **70 pruebas**. Las pruebas nuevas cubren atribución candidato frente a
NOOP, rechazos en etapas media/larga/locked, falta de candidatos estables, imposibilidad de sustituir
un campeón congelado fallido, reproducción y cache de fallos antiguos, reanudación exacta después
de guardar un rechazo y propagación de fallos de controles e infraestructura.

Cuatro linajes originales se reconstruyeron antes del arranque general: 000 SET_COPY, 006
SEQUENCE_LAG, 012 GRID_LOCAL y 027 SEQUENCE_EPISODIC. La auditoría encontró igualdad exacta en
candidatos, métricas, promociones, campeón, configuración, manifiestos de datos y propuestas.
El último incluye un rechazo numérico previo. La auditoría completa de los 209 originales es
obligatoria antes del análisis de la matriz final; estos cuatro casos no la sustituyen.

En el linaje 207, todos los fallos atribuidos correspondieron al candidato, no al NOOP:

| Etapa | Evaluaciones válidas | Rechazos numéricos |
|---|---:|---:|
| Corta | 512 | 14 |
| Media | 60 de 96 promociones | 36 |
| Larga | 14 de 16 promociones | 2 |

El campeón elegido con datos internos pudo evaluarse en el panel reservado. No se modificó una
arquitectura para rescatar candidatos ni se repusieron las promociones fallidas. Este resultado
demuestra recuperación técnica del caso que fallaba, no superioridad científica de sus programas.

## Procedencia

- Código P1: `1f52129084de44457b889ba3fd467ad5d9362ad0782386b53b588fd0ab856c86`.
- Configuración P1: `47776239a9d7ee509f6c3c81799b26f94ae0b5bceec8f9ef17240ca876b7d773`.
- Origen y resultados previos: `artifacts/r1_3_discovery_p1/recovery_origin.json`.
- Pruebas: `artifacts/r1_3_p1_validation/tests_final.xml`.
- Resultado recuperado: `artifacts/r1_3_discovery_p1/runs/207_SEQUENCE_ROUTING_AGING_EVOLUTION/run.json`.
- Código, herramientas y protocolo congelados: manifiestos y `frozen_source.tar.gz` de P1.

El archivo original y su marcador STOP no se borraron. P1 reutiliza la misma muestra y no cuenta
sus resultados como nuevas réplicas. La [enmienda numérica](./R1_3_P1_NUMERICAL_RECOVERY.md)
define la política, límites y comando de reanudación.
