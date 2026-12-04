# GALAXY.4.6-R3

Adaptación del selector a propuestas enriquecidas, con entrenamiento, calibración y evaluación nuevos. No abre GALAXY.5. Conserva R2 y los históricos sin cambios.

Aquí **residual** significa predecir la ganancia que falta entre la prueba corta y el entrenamiento largo: `predicción = precisión_256 + ganancia_aprendida`. No significa haber añadido una ResNet al fenotipo. La mezcla 50/50 reduce a la mitad esa corrección aprendida. El selector evalúa propuestas de la fábrica; esta revisión no convierte al selector en un generador neuronal de programas ni incorpora crecimiento continuo.

- [Plan](PLAN.md)
- [Protocolo congelado antes de la campaña](PROTOCOL.md)
- [Resultados y límites](RESULTS.md): primaria positiva, +1,87 pp [1,06; 2,78] frente a SHORT; no resuelve conservación A.

Desde esta carpeta, `bash run.sh run` ejecuta o reanuda la campaña verificada dentro del aislamiento. Los ajustes se guardan cada 16 updates; los predictores, cada 25. Al finalizar no reinicia los entrenamientos. `bash run.sh audit` mide el panel externo después de cerrar las decisiones; `bash run.sh validate` verifica integridad y separación.

`bash run.sh technical` y `bash run.sh freeze` son etapas previas a la campaña, no deben repetirse para sobrescribir los registros inmutables. El entorno existente se carga desde `env.sh`; no se instala otro entorno ni se reinicia vLLM.
