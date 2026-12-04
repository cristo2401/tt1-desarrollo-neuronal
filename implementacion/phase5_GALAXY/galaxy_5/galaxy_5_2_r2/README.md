# GALAXY.5.2 R2 Diccionarios y bloques aprendidos

Prueba independiente de representación funcional dispersa, biblioteca ejecutable aprendida y combinación de ambas. Continúa el estudio de cobertura y memoria de GALAXY.5.2, sin modificar sus resultados históricos. No implementa todavía un diccionario que se actualice durante la evaluación, un generador neuronal ni un controlador RL nuevo.

**Ejecutada y auditada:** [resultados completos](RESULTS.md). La combinación mejora a RAW BASE en +11,97 pp en el contraste principal, pero el diccionario aislado pierde frente a similitud directa y el criterio completo de adopción sigue sin cumplirse. La biblioteca es la línea más favorable; el [siguiente paso](NEXT_STEPS.md) queda propuesto, no ejecutado. No queda entrenamiento activo de esta tanda.

- [Plan](PLAN.md).
- [Protocolo fijado antes del entrenamiento](PROTOCOL.md).
- Código en `src/galaxy52r2` y pruebas en `tests`.
- Evidencia técnica en `technical_artifacts`.
- Checkpoints, bancos, modelos y decisiones en `artifacts`.
- Evaluación externa y auditoría en `auditor_artifacts`.
- Manifiesto SHA256 de entrega (`auditor_artifacts/delivery_manifest.json`, archivo histórico).

## Reproducción y reanudación

Usar el entorno Mamba existente. Desde la raíz tt1:

```bash
source phase5_GALAXY/galaxy_5/galaxy_5_2_r2/env.sh
g52r2_python=python
```

El origen científico se sella una sola vez con `-m galaxy52r2.isolation freeze`. Cada etapa exige que las fuentes coincidan con ese sello. La secuencia de ejecución es:

```bash
"$g52r2_python" -m galaxy52r2.isolation run TRAIN
"$g52r2_python" -m galaxy52r2.isolation run LEARN
"$g52r2_python" -m galaxy52r2.isolation run CAL
"$g52r2_python" -m galaxy52r2.isolation run CALIBRATE
"$g52r2_python" -m galaxy52r2.isolation learned_seal
"$g52r2_python" -m galaxy52r2.isolation run EVAL
"$g52r2_python" -m galaxy52r2.isolation decision_seal
"$g52r2_python" -m galaxy52r2.auditor
"$g52r2_python" analysis/diagnostics.py
"$g52r2_python" analysis/contracts.py
"$g52r2_python" analysis/figure.py
"$g52r2_python" analysis/supplement.py
"$g52r2_python" -m galaxy52r2.technical integrity
```

Reejecutar una etapa interrumpida reutiliza sus resultados completos y reanuda los ajustes incompletos desde el último checkpoint. No cambiar el código ni los hiperparámetros para reanudar. Cada 64 actualizaciones se guarda modelo, optimizador, RNG y frontera de episodio; se conserva también la generación anterior. `artifacts/STOP` solicita detenerse en la siguiente frontera durable. Retirar ese marcador antes de una reanudación autorizada.

Los sellos no se sobrescriben. Para un estudio nuevo, usar otra revisión con namespace y evaluación nuevos. Una vez entregado el manifiesto final, no ejecutar de nuevo comandos que puedan modificar esta carpeta sellada.

## Comparación y límites

Hay once políticas: tres fábricas cruzadas con tres recuperadores, más dos controles ridge. Las fábricas son RAW, LIBRARY y SHUFFLED; esta última baraja las instrucciones de los bloques aprendidos. Los recuperadores son BASE, DIRECT y SPARSE. Cada política dispone de seis candidatos más NOOP. El entrenamiento de candidatos coincidentes se comparte físicamente, pero se imputa completo al comparar el presupuesto de cada política.

Las redes pequeñas se entrenan en CPU: el benchmark de tres repeticiones fue más rápido que CUDA para este tamaño. Se usan hasta doce procesos con un hilo numérico cada uno y reserva de RAM; no se reinicia vLLM ni se detienen servicios ajenos.

Las cifras describen dos familias sintéticas, con identificador de tarea, una rama candidata y protección explícita de parámetros anteriores. La evaluación contiene programas completos no vistos en TRAIN/CAL, aunque reutilizar fragmentos es precisamente el tratamiento. Los intervalos son condicionales a un diccionario y una biblioteca aprendidos por familia; no estiman variación entre múltiples entrenamientos independientes del metaaprendizaje.
