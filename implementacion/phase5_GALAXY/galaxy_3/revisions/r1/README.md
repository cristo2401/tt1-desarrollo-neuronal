# GALAXY.3-R1 — selección contextual y protección

Revisión independiente de GALAXY.3 V1. Mantiene intactos sus resultados y no autoriza
GALAXY.4 ni implantación autónoma. El [protocolo](./PROTOCOL.md) se congela antes de entrenar.

**Estado: completada, criterio principal no superado.** Se ejecutaron 2.304 contextos nuevos
y se aprobaron 125 tests. R1 reduce daño relativo a V1, pero pierde adquisición; no demuestra
superioridad frente a uniforme. Los perfiles protectores se abstienen. Véanse el
[informe de resultados](./RESULTS_R1.md) y la [ficha del modelo](./MODEL_CARD.md).

## Qué cambia

- Selección de modelos y baselines por utilidad de decisión, no por MAE.
- Orden y atributos de primitivas, posición de entradas y probes de interferencia A/B.
- Ranking aprendido por pares dentro de cada receptor/tarea, comparado con árboles.
- Perfiles separados de adquisición, balance adquisición–retención y abstención conservadora.
- Nuevas familias: 72 de desarrollo, 24 de calibración y 24 de reserva; 2.304 contextos nuevos.

Se reutilizan 1.056 contextos V1 sólo para entrenamiento complementario. La reserva V1 ya
no es test nuevo. Los ocho candidatos de cada pool no fueron seleccionados por eficacia;
incluyen programas con/sin parámetros y con/sin lectura de estado.

## Ejecutar y reanudar

Desde esta carpeta, con el entorno Mamba existente configurado en `run.sh`:

```bash
./run.sh prepare
./run.sh development --workers 12
./run.sh learn
./run.sh reserved --workers 12
./run.sh review
./check.sh
./audit.sh
```

Las etapas son secuenciales; no ejecutar dos coordinadores a la vez. Una etapa completada
reutiliza sus resultados. Una interrupción se reanuda con el mismo comando y los checkpoints
existentes. Un error científico/técnico se investiga antes de repetir; no se sustituyen semillas
ni candidatos fallidos. El límite de sesión es dos horas, con checkpoints cada 16 pasos y
cada época del ranker. No se programa autoarranque.

La representación usa sólo soporte A/B de 64 ejemplos, nunca paneles finales. Las decisiones
reservadas usan hasta dos adaptaciones internas; la auditoría del pool completo cuesta más.
No debe confundirse igualdad de adaptaciones reveladas con igualdad de cómputo total.

`artifacts/implementation_freeze.json` fija el código/protocolo/catálogo. El segundo manifiesto
fija aprendizaje, calibración y selección antes del test. Los resultados son inmutables.
Los diagnósticos adicionales en `analysis/` no seleccionan ni reajustan modelos.
`audit.sh` verifica la entrega final, sus checkpoints, informes y fuentes previas. Los cachés
de herramientas y logs de progreso no forman parte de ese inventario; el log final de tests sí.
La [interfaz de consulta](./interface/README.md) aplica el predictor sellado sin entrenamiento
ni implantación. Su prueba de integración se ejecuta después de sellar el modelo.

Los carriers siguen siendo procedurales 8×48 y las adaptaciones duran 256 pasos AdamW.
Esta revisión no demuestra generalización a datos naturales, crecimiento continuo ni ADN.
