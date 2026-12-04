# GALAXY.5.1 Control aprendido de plasticidad

Estudia si aprender de contrafactuales permite elegir mejor una rama y su régimen de adaptación que congelar siempre o usar replay fijo. [Plan](PLAN.md) y [protocolo previo](PROTOCOL.md). La fase anterior permanece sellada.

**Completada:** [resultados e interpretación](RESULTS.md). El controlador mejora +2,48 pp frente al selector corto; frente al aislamiento obtiene +0,81 pp, IC95% [0,00; 1,97], sin superar el gate primario estricto. No supera a ridge y no demuestra memoria causal robusta. [Siguiente paso propuesto](NEXT_STEPS.md), no ejecutado.

La conclusión canónica está en [audited_summary.json](auditor_artifacts/audited_summary.json). El archivo bruto `summary.json` se preserva, pero su gate positivo era un residuo numérico de coma flotante; la revisión con conteos enteros corrige el gate a negativo sin cambiar modelos ni criterios. Véase `analysis/numerical_review.py`. No utilizar el flag bruto para autorizar otra fase.

Las correcciones previas a evaluación están documentadas en [AMENDMENT_01.md](AMENDMENT_01.md) y [AMENDMENT_02.md](AMENDMENT_02.md). Se verificaron 159 pruebas distintas y la integridad de 242.635 archivos históricos. Los checkpoints y modelos quedan guardados; no hay entrenamiento pendiente de esta tanda.

## Ejecutar y reanudar

```bash
source implementacion/phase5_GALAXY/galaxy_5/galaxy_5_1/env.sh
python -m galaxy51.isolation run
```

Se usa el entorno Mamba existente. No se instala software ni se inicia vLLM. La misma orden omite trabajos completos y reanuda checkpoints. El marcador `artifacts/complete.json` convierte un relanzamiento en una operación sin cambios. Un segmento activo guarda cada16 actualizaciones y conserva dos generaciones. Un banco incompleto se reconstruye determinísticamente. Una pérdida de energía puede perder hasta15 actualizaciones por segmento activo; no borres artefactos para reanudar.

Tras completar la ciencia, el auditor sella las decisiones antes de leer paneles externos:

```bash
python -m galaxy51.audit
python -m galaxy51.counterfactual_audit
```

No se vuelve a entrenar ni se ajusta el controlador después de la evaluación externa. Cualquier revisión científica requiere un nuevo protocolo y nuevas semillas.

## Separación de responsabilidades

La fábrica sigue siendo tipada y no neuronal. El predictor aprende residuales de resultados cortos a largos. El selector decide programa y plasticidad; la poda sigue bajo una guardia determinista. El experimento tiene identidad de tarea y el lugar de inserción PRE_BODY fijo. No es todavía RL, genoma autónomo ni routing condicionado por la entrada.

Los artefactos técnicos usan namespaces separados. Los resultados TRAIN/CAL incluyen todas las opciones, no sólo ganadores. El conjunto EVAL usa contextos nuevos y grupos de grafos candidatos disjuntos; las primitivas y las anclas P no son inéditas. El diagnóstico externo de opciones rechazadas está fuera del sandbox del controlador.
