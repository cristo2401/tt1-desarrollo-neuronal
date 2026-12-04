# GALAXY.5.2-R6 · Transferencia de canal

Se conserva el programa elegido en desarrollo por R5, el escritor espacial y la compuerta. El objetivo primario es mejorar la respuesta nativa del organismo ante un nuevo índice de canal y una geometría nueva, sin etiquetas del dominio de prueba. Se usarán 24 organismos nuevos como muestra principal y 12 organismos R5 como réplica de transferencia (los dos primeros de cada grupo de cuatro). Los nuevos aprenden A durante 256 actualizaciones, SET durante 512 y GRID durante 1.024 con el mecanismo conjunto de R5. Los doce heredados empiezan desde sus checkpoints reales. Cada receptor da origen a cinco condiciones emparejadas.

## Interfaz y controles

1. **Nativa.** Continúa entrenando la ruta conjunta de R5.
2. **Lectura final compartida.** Una MLP escalar común puntúa los 48 componentes del estado demorado y combina sus valores y pesos de atención para predecir la clase. Reemplaza el clasificador GRID y mide si basta con intercambiar las coordenadas ya mezcladas del estado.
3. **Entrada uniforme.** Promedia los 47 sensores físicos con igual peso antes del programa. Usa la misma proyección posterior que la entrada aprendida.
4. **Entrada compartida.** Aplica una MLP común al vector de ocho posiciones de cada sensor y a sus cuadrados. Cuatro ponderaciones softmax sobre sensores producen cuatro mezclas por posición. Una proyección aprendida las devuelve a la interfaz de 47 canales que consume la ruta R5. El marcador temporal pasa intacto. No se entrega ningún identificador de sensor, geometría ni etiqueta al modelo.
5. **Entrada y lectura compartidas.** Combina la cuarta y la segunda intervención.

El estado episódico sigue teniendo 48 componentes. El cuerpo y las rutas anteriores se protegen como en R5. Los cinco brazos usan las mismas semillas, lotes, 768 actualizaciones adicionales AdamW con tasa 0,003, 32 pares por lote y demoras 1/2 alternas. Las capacidades adicionales difieren y se informarán. El comparador primario es entrada compartida con cabeza R5 frente a nativa. El control positivo de reasignación es una permutación fija de los siete sensores reservados a 0–6 en todo el episodio. Una rotación interna de esos siete constituye el control de permutación.

## Dominios y aperturas

Los canales portadores de GRID en ajuste son 0–31. Los reservados son 32–37 y 39, distintos de los portadores de R5 tanto en ajuste como en su evaluación y del canal SET 38. Todos los índices sensoriales contienen ruido durante el entrenamiento. Las geometrías de ajuste son los patrones equilibrados densos conocidos de R5. Las nuevas tienen tres signos positivos, tres negativos y dos ceros, con la primera celda positiva en el patrón de referencia. Cambiar el signo completo cambia la etiqueta. Se conservan los gemelos con ruido idéntico y llamadas posteriores idénticas. Esta tarea mantiene la referencia espacial fija y un único canal informativo.

Se sellan fuentes, protocolo y luego todas las redes entrenadas antes de TEST. Se usan 512 pares por receptor, dominio y demora. Se evalúan conocido, sólo geometría nueva, sólo canal nuevo y novedad conjunta, con demoras 2 y 4. Se informa aparte una prueba conjunta con mayor ruido (0,60 frente a 0,30). En la prueba principal se borra e intercambia el estado y se mide la invariancia de los logits al permutar sensores. Se verifica igualdad de las salidas A/SET antes y después de GRID. La unidad estadística es el receptor.

## Transferencia inmediata y adaptación

El criterio de adopción exige en los 24 nuevos, demora 2 y doble novedad, ganancia media de al menos 5 pp, límite inferior del IC 95 % positivo, exactitud de al menos 75 %, límite inferior de la diferencia en el dominio conocido mayor o igual a −2 pp y conservación exacta de A/SET. Los IC usan 20.000 remuestreos pareados de receptores. Los demás contrastes son descriptivos. El resultado de los doce históricos se calcula por separado. Se informa el valor de azar, 50 %, y la comprobación técnica de observabilidad por energía del canal.

La adaptación supervisada añade una corrección logística de 48 pesos y un sesgo a los logits nativos usando el estado demorado congelado. Cada ajuste comienza desde cero y usa sólo un prefijo de 1, 4, 16, 64 o 256 pares de soporte independientes en el dominio nuevo; cero pares usa exactamente los logits originales. Se aplica estandarización de soporte con suelo 0,1, penalización L2 fija de 0,1 y optimización Newton amortiguada. No se escoge la penalización en TEST. Se mide el cruce del 75 % en la media externa y se comprueba el dominio conocido con el mismo adaptador. El primer presupuesto observado por encima del umbral es una resolución de la rejilla de medición, no un mínimo exacto. Se guardan las correcciones para repetir la inferencia adaptada.
