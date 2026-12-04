# Phase 5.6 — enmienda prospectiva de genoma residual seguro

Phase 5.5 se cierra sin reinterpretar sus resultados. La ventaja genotípica de retención fue pequeña,
heterogénea por historia y acompañada por daño claro de adquisición; el genoma tampoco aceleró la
recuperación. El diagnóstico de descubrimiento mostró escrituras saturadas en genes MLP/CONV.

Phase 5.6 cambia una sola familia causal: cómo se escribe y aplica el genoma. El actor fenotípico fuerte
de Phase 5.5 queda congelado. Un actor PPO nuevo aprende mantener o cambiar genes; una compuerta
dependiente del contenido multiplica los genes crudos antes de sumarlos a logits fenotípicos. Costos de
escritura, magnitud y apertura de compuerta hacen que desviarse de la política base tenga que ganarse.

Se usan semillas canónicas nuevas y se repiten las mismas tres pasadas. Se incluye el controlador
conjunto v1 en las mismas semillas, por lo que `SAFE_JOINT_RL - LEGACY_JOINT_RL` es pareado. Los
criterios están en `configs/preregistered_phase5_6.json`; no se modificarán después del entrenamiento
del nuevo controlador.

