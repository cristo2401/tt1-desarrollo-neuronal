# Phase 5.7 — enmienda de evaluación de la política PPO

Estado: `AMENDED_BEFORE_CANONICAL`; el piloto 8998 queda excluido.

El piloto mostró que la distribución PPO usa las cinco opciones durante entrenamiento, mientras el
argmax en una vida corta colapsa a mantener/borrar y nunca escribe. Esto es una discordancia entre el
objeto entrenado (política categórica) y el evaluado (política greedy), detectada antes de abrir ninguna
semilla canónica.

En adquisición canónica, `OPTION_JOINT_RL` y `OPTION_GENOME_FROZEN_RL` muestrearán acciones de la
política congelada usando la semilla preregistrada de la vida. No habrá updates del controlador. En
inferencia congelada y recuperación se usará argmax determinista. La ablación de genoma congelado
muestrea las mismas distribuciones pero no aplica las opciones al genoma. `OPTION_MEMORY_RESET_RL`
también muestrea, reiniciando el GRU antes de cada tarea.

Ningún resultado `T_TEST_P5` fue consultado para esta decisión. No cambian semillas, endpoints,
duración, controles ni criterios. Se registrarán opciones y probabilidades para auditar la política.

