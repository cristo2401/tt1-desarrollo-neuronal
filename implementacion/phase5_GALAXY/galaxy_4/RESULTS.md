# GALAXY.4 Resultados del puente de fábrica

23 de octubre de 2026. **La apertura experimental está implementada y el piloto está terminado. GALAXY.4 no está completa: se detuvo en su criterio de oportunidad antes de entrenar el ADN.** No se ejecutaron GALAXY.4.5 ni GALAXY.5 y la reserva permanece cerrada.

La fábrica encuentra piezas que mejoran la adquisición de B. Sin embargo, la oportunidad adicional de elegir según contexto, estimada mediante otra inicialización, es +0,431 puntos porcentuales frente al mejor control sencillo: queda bajo el mínimo prospectivo de +0,500. Su intervalo descriptivo incluye cero. No se rebaja ese umbral ni se utilizan los bloques restantes para buscar un pase.

## Qué se implementó y ejecutó

Se reutilizó el núcleo certificado y el entrenamiento previo sin editar sus fuentes. El nuevo carrier conserva P aprendida en PRE_BODY y permite instalar Q en PRE_BODY o POST_BODY. Dentro del mismo sitio mantiene la composición paralela; entre sitios hay composición ordenada a través del cuerpo. Sus pruebas reproducen exactamente el comportamiento anterior cuando coinciden los sitios.

Se prepararon 36 bloques sin consultar resultados de calidad. El piloto ejecutó los doce prefijados, con tres layouts y capacidades mixtas o igualadas. Los otros 24 sólo tienen catálogo; no se entrenaron sus organismos.

| Elemento | Ejecutado |
| --- | ---: |
| Bloques independientes piloto | 12 |
| Padres aprendidos y cualificados | 60 de 60 |
| Padres con uso detectable de P | 60 de 60 |
| Precisión A media de cualificación | 93,62 % |
| Intentos de búsqueda | 1152, 384 por método |
| Candidatos válidos entrenados a 64 pasos | 839 |
| Continuaciones del mismo candidato hasta 256 pasos | 144 |
| Controles NOOP de descubrimiento | 12 |
| Programas seleccionados distintos | 72 |
| Contextos de transferencia | 96 de 96 |
| Brazos B de transferencia | 1248 |
| Ajustes del ADN o RL | 0 |

Los 1248 brazos son 96 NOOP, 576 piezas y 576 controles estáticos únicos. PARAM y MAC coinciden para estas piezas bajo la convención de MAC utilizada, por lo que comparten medición; no se cuentan como dos réplicas. Igualar MAC no iguala operaciones no MAC, estado, latencia o todo el coste de aprendizaje.

De los 313 intentos rechazados, 170 eran duplicados canónicos, 102 incumplían el objetivo paramétrico igualado, 21 excedían el presupuesto de parámetros y 20 violaban dependencias de operaciones de pares. Consumieron su intento, sin reemplazo gratuito. No hubo fallos numéricos de entrenamiento entre los brazos ejecutados.

## Políticas sobre el catálogo transferido

Cada política propone una pieza y la compara internamente con NOOP. Los empates conservan NOOP. La precisión exterior no decide aceptación. Los resultados siguientes son de desarrollo, con intervalos descriptivos por bloque dentro de layout; no constituyen confirmación ciega.

La política **campeón de descubrimiento** escoge, entre los tres campeones del bloque, el que obtuvo la mejor validación interna larga en descubrimiento. No usa un ADN aprendido ni selecciona por el resultado exterior de transferencia. Es reutilización de búsqueda previa y su coste de obtención no es gratuito.

| Política | B frente a NOOP | IC descriptivo 95 % | Cambio adicional en A frente a NOOP |
| --- | ---: | --- | ---: |
| Uniforme entre seis posiciones | +1,469 pp | [+1,006; +1,923] | −3,870 pp |
| Mayor capacidad | +2,782 pp | [+1,608; +4,036] | −7,110 pp |
| Campeón de descubrimiento | **+3,350 pp** | [+2,362; +4,378] | −8,580 pp |
| Referencia cruzada entre inicializaciones | +3,781 pp | [+2,570; +5,010] | −9,615 pp |

La referencia cruzada utiliza información de otra inicialización que no está disponible a la política real. Mide una oportunidad, no un selector desplegable ni un techo matemático.

El campeón de descubrimiento obtiene 63,994 % de precisión B y conserva 60,276 % de A tras B. Acepta una pieza en 77,08 % de los contextos. La mejora en adquisición no acredita conservación: sacrifica A respecto del mismo padre adaptado mediante NOOP. El diseño principal conserva la limitación del cabezal compartido sin contexto de tarea; no es la prueba futura de memoria libre de ambigüedad.

## Por qué se detuvo

El protocolo exigía que la recomendación cruzada superara al mejor de tamaño, uniforme y campeón de descubrimiento por al menos +0,5 pp. El mejor simple fue el campeón de descubrimiento.

- Diferencia: **+0,431 pp**.
- IC descriptivo 95 %: **[−0,001; +0,997] pp**.
- Cobertura de pares: 100 %.
- Padres cualificados: 100 %.
- Diferencias por layout: SET −0,204 pp; SEQUENCE +0,357 pp; GRID +1,141 pp.

Se cumplen cobertura, cualificación y signo positivo en dos layouts, pero no la magnitud mínima. Al dejar fuera un bloque cada vez, la diferencia permanece positiva, entre +0,180 y +0,562 pp; esto no convierte el resultado en un pase. La dispersión con sólo doce bloques aconseja una interpretación acotada.

Frente a tamaño, la referencia cruzada mejora aproximadamente +0,999 pp. El límite aparece al compararla con una estrategia sencilla más fuerte que ya reutiliza búsqueda. No concluimos que no exista señal contextual; concluimos que **esta campaña no obtuvo la evidencia incremental prefijada para escalar el ADN**.

La guardia de software se probó: solicitar desarrollo después de este resultado produce un error antes de iniciar trabajos. No se abrieron los 24 bloques restantes, no se cambiaron horizonte ni comparador y no se añadieron variantes de rescate.

## Qué aportaron los buscadores

Estos contrastes son de piezas implantadas directamente, no de las políticas con rechazo interno de la tabla anterior. Cada pieza usa pesos nuevos al transferirse. No deben compararse como si fueran el mismo estimando.

| Campeón de cada método | B frente a NOOP | B frente a su estático PARAM |
| --- | ---: | ---: |
| Uniforme tipado condicionado por capacidad | +2,515 pp | −0,594 pp |
| Caminata de mutaciones | +2,474 pp | −0,474 pp |
| MAP-Elites | +1,664 pp | −1,483 pp |

Los intervalos de los campeones uniforme y caminata frente a PARAM incluyen cero; el de MAP queda bajo cero. No se demuestra superioridad de caminata frente a uniforme, ni que los dos primeros sean equivalentes al control estático.

Los no campeones producen, respectivamente, +0,939, +0,969 y −0,035 pp frente a NOOP. Se conservaron en el atlas: estudiar sólo los campeones ocultaría esta heterogeneidad.

En el contraste operacional, la política de campeón de descubrimiento queda **−0,452 pp frente al estático de esa misma propuesta**, IC [−1,016; +0,045], con cobertura de 96 contextos. Es una brecha observada pequeña e incierta, no una demostración de igualdad ni de superioridad. No se compara numéricamente como una mejora respecto de GALAXY.3.5: cambian catálogo, receptor, sitios y protocolo.

## Conclusiones permitidas

1. La búsqueda y reutilización de estructuras ofrecen una mejora reproducida dentro de este piloto frente a no añadir una pieza.
2. Un control sencillo que aprovecha la validación de descubrimiento es fuerte; el ADN deberá justificar qué añade frente a él.
3. El contexto parece más prometedor en GRID, pero aislar esa familia después de ver el resultado sería una nueva hipótesis, no un pase de esta campaña.
4. Las primitivas no quedan invalidadas. Tampoco se ha demostrado que generen mejores modelos que los estáticos comparados o que conserven A.
5. No se puede concluir nada sobre un ADN neuronal, RL de construcción o refinamiento de GALAXY.4.5: no se entrenaron aquí.

Un posible estudio posterior podría centrarse en si el ADN amortiza la búsqueda ya útil, o en confirmar la oportunidad contextual con un protocolo nuevo. Elegir esa pregunta requerirá fijar su estimando y presupuesto antes de obtener datos nuevos. No se presenta como una continuación automática autorizada por este resultado.

## Validación e integridad

Pasaron **37 pruebas**: 23 nuevas y 14 heredadas, incluidas neutralidad y reanudación exacta en CUDA. Las 1248 inserciones de transferencia pasaron neutralidad de logits y estado público. El replay de los 1152 intentos reproduce exactamente propuestas, genealogía y los 36 estados finales de búsqueda; las 144 continuaciones conservan el horizonte corto registrado. Las dos últimas regresiones comprueban que consultar estado no escribe resultados y que repetir `freeze` verifica el original sin sustituirlo por las auditorías añadidas después.

Se verificaron los 88 archivos del freeze científico. Los manifiestos históricos de GALAXY.3.5-R2 y R3 conservan sus **155669 y 852 archivos**, sin diferencias detectadas. La auditoría posterior sólo leyó datos y generó informes derivados: cero updates nuevos y ningún cambio de gate.

El benchmark técnico eligió doce trabajadores CPU: 0,515 segundos para doce trabajos medidos tras warmup, frente a 6,528 segundos con dos trabajadores CUDA en ese panel. Es una medición de estas redes pequeñas, no una afirmación de que CPU sea superior para todo el proyecto. La 5090 sí se utilizó para benchmark y certificación; no hubo fits neuronales del ADN a los que asignarla.

El ledger registra **114,43 segundos de campaña científica activa**, con 915,54 segundos acumulados de entrenamiento en workers paralelos. No incluyen implementación, benchmark, pruebas ni auditoría de archivos; no son el tiempo total de esta tarea. Los artefactos ocupan aproximadamente 970 MiB y conservan checkpoints reanudables. No quedan procesos de entrenamiento activos.

Por instrucción del usuario, `jarbis-vllm.service` quedó **detenido y deshabilitado**, sin restauración automática y sin borrar el modelo ni su configuración. La VRAM observada al cierre fue aproximadamente 944 MiB ocupados. Para volver a habilitarlo cuando se solicite: `systemctl --user enable --now jarbis-vllm.service`.

## Fuentes de la entrega

- [Protocolo congelado](./PROTOCOL.md).
- [Estado de implementación y límites](./IMPLEMENTATION_STATUS.md).
- [Análisis principal](./artifacts/pilot_analysis.json).
- [Auditoría científica posterior](./artifacts/scientific_audit.json).
- [Integridad histórica](./artifacts/historical_integrity.json).
- [Benchmark técnico](./artifacts/hardware_benchmark.json).
- Pruebas finales (`./artifacts/tests_final.xml`, archivo histórico).
- Manifiesto de entrega y hashes (`./artifacts/delivery_manifest.json`, archivo histórico).

Se conserva el resultado completo, incluida la condición que detuvo el avance. Terminar este piloto no equivale a dar GALAXY.4 por resuelta.
