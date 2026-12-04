# Atribución complementaria del estado de P y Q

Se registra después de completar los 45 ajustes y consultar el análisis principal y el panel de memoria. Es un análisis exploratorio posregistro, no una hipótesis confirmatoria nueva. No modifica el protocolo principal, no ajusta pesos ni agrega candidatos/semillas al entrenamiento.

Motivo: borrar simultáneamente todo el estado demuestra dependencia de memoria del par, pero no permite atribuirla al candidato Q. Esto importa especialmente cuando Q permanece cerrado y P sí usa estado.

Se usan exactamente los mismos 36 pares del panel fijado previamente, con sus checkpoints a 256 actualizaciones. Tras la primera llamada natural se compara la segunda llamada natural con: reset sólo de P, reset sólo de Q, permutación sólo de P y permutación sólo de Q. Cada intervención opera en ambos canales explícitos pero conserva la otra rama. Las permutaciones comparten semilla entre políticas. Se comprueban namespaces, ausencia de mutación del estado de origen y hashes del donante.

Se registran RMS de logits y diferencia de precisión natural−intervención. No se eligen ejemplos favorables, no se refitea el evaluador y no se calcula una nueva proclamación de superioridad a partir de este panel. Una rama causalmente activa puede ser perjudicial o irrelevante para la precisión. Se conserva el análisis principal sin sobrescribirlo.
