# GALAXY.3.5 Compatibilidad relacional multiescala

Estado al 15 de octubre de 2026: **contratos implementados, piloto y diagnóstico supervisado
ejecutados; campaña principal y reserva todavía pendientes**.

El [plan](./PLAN.md) desarrolla la extensión ya acordada de GALAXY.3: relaciones entre primitivas,
programas y organismo, atención opcional y refinamiento de representaciones durante 0, 1 o 3
iteraciones. No genera parches ni adelanta el controlador de GALAXY.4–5.

Se implementó el carrier de dos programas, estado aislado, inserción neutral, rollback,
checkpoints completos, IR relacional, controles incrementales, evaluadores supervisados y
consulta en sombra. La cohorte de P establecida tiene contrato y pruebas, pero aún no una
campaña científica ni predictor ajustado. La retención no se usa como veto universal.

Resultados y alcance: [informe del piloto](./RESULTS_PILOT.md), [ficha de dominio](./MODEL_CARD.md)
y [siguiente punto de decisión](./NEXT_GATE.md). Hay 3.648 trayectorias factoriales,
117 ajustes de evaluadores y 240 retornos a A. Ningún evaluador ha demostrado superar a
la regla por tamaño; no se promueve atención/refinamiento ni se declara cerrada GALAXY.3.5.

## Ejecutar y reanudar

Desde la raíz de `tt1`, sin instalar otro entorno:

```bash
bash phase5_GALAXY/galaxy_3_5/check.sh
bash phase5_GALAXY/galaxy_3_5/run.sh status
bash phase5_GALAXY/galaxy_3_5/run.sh audit
```

Los comandos de entrenamiento usan explícitamente el Python del entorno Mamba
`ml-repro-pytorch`. Los trabajos ya terminados se reutilizan; no se borran para repetirlos:

```bash
bash phase5_GALAXY/galaxy_3_5/run.sh pilot --workers 12 --device cpu --max-seconds 7200
bash phase5_GALAXY/galaxy_3_5/run.sh learn --workers 1 --device cuda --max-seconds 7200
bash phase5_GALAXY/galaxy_3_5/run.sh diagnostics --workers 12 --device cpu
bash phase5_GALAXY/galaxy_3_5/run.sh depth-control --workers 1 --device cuda
```

Los checkpoints de adaptación se publican atómicamente cada 16 updates, y los de predictor
cada época; conservan dos generaciones y checkpoints de los horizontes. Una interrupción
en un episodio repite desde el último update publicado, no serializa un grafo de autograd vivo.
La colección drena los trabajos activos cuando recibe una pausa. `learn` interrumpe de forma
segura al alcanzar su sesión o recibir señal. El anexo de profundidad es un lote pequeño
reanudable, sin planificador de sesiones propio.

`pilot` rechaza ejecutar una cohorte principal. No hay procesos de entrenamiento ni servicios
persistentes dejados en ejecución al entregar esta versión. No se tocaron los resultados
congelados de GALAXY.3 V1/R1/R2/R3.

## Registros

- [Protocolo de datos](./PROTOCOL.md), congelado antes de obtener etiquetas.
- [Diagnóstico supervisado](./LEARNING_PILOT_PROTOCOL.md), registrado antes de ajustar modelos.
- [Memoria y retorno](./PILOT_DIAGNOSTICS_PROTOCOL.md), panel elegido sin resultados de esas intervenciones.
- [Anexo del control sin pesos compartidos](./DEPTH_CONTROL_ADDENDUM.md), añadido explícitamente en desarrollo.
- Resultados numéricos en `artifacts/pilot/analysis.json`, `learning/results.json`,
  `depth_addendum/results.json` y `gate_review.json`; manifiesto de entrega en `artifacts/delivery_manifest.json`.

Referencias del proyecto:

- [Estado vigente de GALAXY.3](../galaxy_3/CURRENT.md).
- [Revisión R3](../galaxy_3/revisions/r3/REVIEW.md).
- [Acuerdo y fronteras multiescala](../CONTINUAL_DEVELOPMENT_NORTH_STAR.md).
