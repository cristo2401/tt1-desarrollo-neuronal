# Incidencias técnicas R2

Ninguna de las correcciones siguientes cambia semillas, catálogo E, datos, umbrales, arquitecturas ni etiquetas.

1. El benchmark inicial encontró OOM de CUDA en procesos nominalmente CPU mientras vLLM se reiniciaba. Se aisló CUDA en workers CPU antes de recoger E. Los logs fallidos se conservan. Se detuvo temporalmente el servicio de usuario `jarbis-vllm.service`, autorizado por el usuario; detener sólo el contenedor no bastaba porque systemd lo reiniciaba.
2. Un benchmark de 32 updates quedó dominado por el arranque de procesos. Antes de E se repitió con 256 updates, checkpoints/evaluaciones completas y nueve estratos. Eligió 12 workers CPU. El benchmark posterior del evaluador, con objetivos sintéticos, favoreció CUDA por aproximadamente 12,9× por paso. Son cargas diferentes.
3. La comprobación de hash de las nuevas etapas requería `Path`, no `str`. Se corrigió antes de producir el diseño del diagnóstico y antes del primer fit. El error inicial se conserva en `diagnostics.log`.
4. **E1, después del freeze de aprendizaje:** dos workers intentaron reservar un fit simultáneamente. El lock compartido del ledger era de exclusión inmediata y rechazó al segundo antes de iniciar su ajuste. El único ajuste completado fue `C0_fold0_seed3512`; se conserva. El adaptador independiente `execution.py` añade espera acotada sólo al lock compartido, manteniendo la exclusión inmediata para trabajos individuales. El learner congelado no se edita; `execution_patch_E1.json` registra sus hashes y cero fits correctivos. Se prueba con 40 reservas concurrentes y se reanuda mediante `learn.sh`.

El panel de estado incluye 18 contextos × 5 brazos × 28 consultas planificadas. Además realiza 90 comprobaciones idénticas contra el evaluador heredado para validar la instrumentación. Son verificaciones técnicas extra, no observaciones independientes ni ajustes: se declaran por separado del máximo de 2520 consultas del panel. El reloj de la etapa contabiliza también esas comprobaciones.

## Optimización E2

La construcción discreta de pares de ranking provocaba muchas sincronizaciones CUDA. Se mueve esa indexación a CPU; se conservan las operaciones flotantes, el orden de los grupos, la reducción y el gradiente del objetivo. Veinte pruebas CPU/CUDA con ausencias y orden aleatorio, más 54 comparaciones que cubren todos los márgenes registrados, exigen igualdad bit a bit de pérdida y gradiente. Otras dos pruebas comparan ocho updates AdamW completos en CPU/CUDA, también bit a bit. La medición intercalada del componente dio 72,60 ms frente a 7,81 ms (9,3×); no equivale a 9,3× para todo el entrenamiento.

No se edita el learner ni el modelo congelado. El adaptador E2 aplica exclusivamente esa sustitución validada, después de cerrar ordenadamente la sesión E1 y dejando intactos todos sus ajustes terminados. El registro `execution_patch_E2.json` fija hashes y lista qué ajustes preceden a la optimización. No se reentrenan semillas para mejorar resultados, no hay fits correctivos ni cambios de backend.
