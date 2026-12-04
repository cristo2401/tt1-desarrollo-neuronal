# GALAXY.5.2-R5 · Escritura espacial y retención

Campaña completada el 29 de noviembre de 2026. En 24 organismos nuevos, la combinación alcanzó 77,64 % con geometría nueva y canal conocido. Frente al cambio simultáneo de geometría y canal llegó a 50,33 % y el criterio principal quedó incumplido. [Informe completo](RESULTS.md) · [Protocolo](PROTOCOL.md) · [Figura](analysis/resultados.png)

El experimento reutiliza el cuerpo y la cabeza del organismo GALAXY.5 y evalúa programas físicos de los bancos TRAIN de R3. La extensión se aplica exactamente en la operación de escritura. Cada ruta produce logits y actualiza su estado al recibir una llamada. El entrenamiento vectorizado conserva pesos y gradientes independientes para cada organismo y comparte el calendario de ejemplos entre brazos emparejados.

Desde la raíz de TT1, los siguientes comandos usan el entorno Mamba existente.

```bash
R5=phase5_GALAXY/galaxy_5/galaxy_5_2_r5
bash "$R5/run.sh" -m pytest -q -p no:cacheprovider test_r5.py
bash "$R5/run.sh" experiment.py
bash "$R5/run.sh" mechanisms.py
bash "$R5/run.sh" verify.py
```

Con la entrega presente, el ejecutor verifica los archivos sellados. En un ajuste interrumpido recupera pesos, optimizador y paso desde la última frontera de 128 actualizaciones. Los paneles y las minibatches se regeneran con semillas por receptor. El acceso normal a pesos individuales está en `experiment.get_group`; `native.Recipient` permite consultar A, SET y GRID con el cuerpo compartido. Los manifiestos guardan las rutas absolutas de este workspace.

[Resumen primario](artifacts/summary.json) · Resultados por organismo (`artifacts/test`, archivo histórico) · [Pruebas de mecanismo](mechanism_artifacts/results.json) · [Repetición desde checkpoints](analysis/verification.json)
