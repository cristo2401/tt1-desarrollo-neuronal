# GALAXY.5.2-R3 · Elegir dónde y qué insertar

Revisión ejecutada el 29 de noviembre de 2026. Un selector que conoce la tarea, el receptor y las respuestas funcionales de la pieza alcanzó 75,92 % de exactitud en memoria episódica. La selección sencilla con la misma biblioteca alcanzó 69,86 %. R3 cumple el criterio primario de adopción dentro de sus dos familias sintéticas. La memoria espacial sigue abierta. [Resultados e interpretación](RESULTS.md) · [Protocolo y enmienda previa](PROTOCOL.md) · [Resumen numérico](artifacts/v2/summary.json)

## Diseño

Cada receptor recibe doce padres. En cada padre se compara el efecto de insertar el bloque aprendido, permutar las mismas instrucciones y conservar el padre intacto. Las tres versiones comparten inicialización, receptor y datos. Las políticas eligen entre oportunidades de inserción ya generadas. En esta revisión el selector aprende a puntuar oportunidades. La exploración del sitio y la síntesis del padre corresponden a la fábrica.

Los artefactos se ubican en [artifacts/v2](artifacts/v2). Las fuentes del primer intento, detenido antes del entrenamiento del selector al detectar falta de cobertura, se conservan en [technical/initial_sources](technical/initial_sources). Los análisis escritos tras cerrar la prueba se ubican en [analysis](analysis) y sus salidas en [technical](technical).

## Ejecutar y verificar

Desde la raíz de TT1 se puede usar el entorno Mamba existente con estos comandos.

```bash
R3=phase5_GALAXY/galaxy_5/galaxy_5_2_r3
bash "$R3/run.sh" campaign.py
bash "$R3/run.sh" -m pytest -q -p no:cacheprovider test_contracts.py
bash "$R3/run.sh" analysis/check_delivery.py
bash "$R3/run.sh" analysis/parity.py
bash "$R3/run.sh" analysis/paired_results.py
```

El primer comando verifica el manifiesto de la campaña terminada. Durante una ejecución incompleta continúa desde los checkpoints existentes. El experimento guarda el estado del optimizador cada 256 actualizaciones y conserva dos generaciones del checkpoint de progreso cuando están disponibles. El archivo `artifacts/v2/STOP` solicita una pausa en los puntos previstos por el ejecutor. Hay que retirarlo para reanudar. Los manifiestos identifican los archivos por su ruta absoluta en este workspace. El contraste de paridad requiere CUDA.

La [auditoría independiente](technical/audit.json) comprueba los hashes, los tríos, los presupuestos de selección y los resultados por receptor. La [prueba de paridad](technical/live_parity.json) incluye programas activos de ambas familias. El [suplemento](technical/paired_results.json) presenta contrastes descriptivos y costes desglosados. El [marcador de término](artifacts/v2/complete.json) referencia el manifiesto científico final.
