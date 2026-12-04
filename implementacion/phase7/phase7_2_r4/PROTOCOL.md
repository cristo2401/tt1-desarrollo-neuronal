# 7.2-R4 · Reactivación selectiva en una liga continua

## Qué se pone a prueba

R3 encontró que, en 335 retornos a una habilidad adquirida cuya rama original seguía en el archivo, la lectura externa de esa rama alcanzaba 75 % de acierto en 325 casos y el umbral individual en 108. La intervención actual debe elegir con la señal pública, pagar la plaza que ocupa y vivir con las consecuencias. La hipótesis es que aprender cuándo reactivar y qué residente estacionar aumenta el recuerdo al llegar y reduce el tiempo hasta recuperar el nivel original, manteniendo el desempeño conjunto.

## Qué recibe cada jugador

Se conservan la arena de flechas de R3, el genotipo, dos puestos residentes, un único puesto de archivo, dos etiquetas de enrutamiento y la misma educación. Las reglas consisten en seguir, invertir y girar un cuarto de vuelta. Se cruzan el orden de aprendizaje y el orden de retorno en ABCAB, ABCBA, BACAB y BACBA. También se equilibran las identidades visuales, el sentido del giro y la proximidad de la tercera señal. Cada miembro juega 96 partidas por bloque, cinco bloques y 40 decisiones por partida. El rival es el otro miembro de su liga, que también aprende y cuya instantánea se renueva cada ocho encuentros. Todos los métodos reciben exactamente los mismos nacimientos, tableros, asientos, sorteos de acciones y oportunidades.

Cada rama física puede conservar dos registros pequeños de contexto. Cada registro contiene una señal pública, su número de observaciones, la edad de la última visita y tres medias móviles de confianza y recompensa positiva o negativa. Si aparece un tercer contexto se reemplaza el menos observado, con desempate por antigüedad. Las fichas existen en todos los controles y desaparecen cuando la rama pierde físicamente sus pesos. La decisión recibe distancias entre señales, evidencia previa de cada rama y datos de su posición en el enrutador. No recibe nombres de habilidades, aciertos del examinador, identidad del rival, calendario futuro ni posibilidad de ejecutar pesos archivados antes de elegir. Se registra el espacio adicional de estas fichas y el tamaño del selector.

Existe una oportunidad de acceso cuando cambia la señal visible, antes del primer movimiento y de cualquier actualización de pesos. En el resto de la vida siguen las oportunidades históricas de R3, tras las partidas 4, 20, 36, 52, 68 y 84 de cada bloque posterior a la educación inicial. Las tres acciones históricas son reusar, copiar y explorar. Mientras el archivo está vacío se ejecuta la decisión histórica. Con archivo disponible, el selector puede conservar la anatomía, ejecutar la propuesta histórica o despertar la rama estacionando a cualquiera de los residentes. El intercambio físico recupera los bytes originales, vuelve a asociar la etiqueta de la plaza con la señal visible y deja el otro prototipo en su sitio. Se mide qué rama responde finalmente, incluso si un empate de enrutamiento impide el acceso solicitado.

## Desarrollo y congelación

Los mundos de R4 tienen semillas nuevas. Cuatro ligas de piloto comprueban el funcionamiento. En 96 ligas de desarrollo, varias políticas de recogida cubren decisiones históricas, búsquedas por señal y exploración aleatoria. Ante cada oportunidad con archivo se clona el mismo estado y se ejecutan todas las acciones legales. Los gemelos comparten rival, mapas y sorteos en ocho partidas adicionales con la misma regla y entrenamiento de pesos. El examinador de desarrollo etiqueta las variaciones frente a conservar la anatomía, para la regla actual y las demás, en el acto y después de ocho partidas. También etiqueta el mayor daño inmediato a otra regla. Los nombres y etiquetas de este examinador quedan fuera del selector desplegado.

Un bosque de 24 árboles extremadamente aleatorizados predice esos cinco efectos, con profundidad máxima 9 y al menos 12 filas por hoja. La utilidad combina por mitades el beneficio actual e inmediato a ocho partidas, añade un peso al efecto medio en otras habilidades y descuenta 0,12 veces el exceso sobre 3 puntos de mayor daño inmediato. El reuso puro vale cero por construcción. Se prueban tres parejas de peso de conservación y margen mínimo para despertar, de (0,5; 1), (1; 2) y (1,5; 4). En un panel separado de 64 ligas se elige la mayor puntuación formada por 45 % de acierto al retorno, 35 % de la media de las tres reglas al final de los dos retornos y 20 % de la fracción de las 96 partidas ahorradas para alcanzar un acierto absoluto de 90 %. Se descuentan tres puntos por cada punto de media final que caiga más de tres bajo R3. Los empates favorecen el orden acceso, equilibrio y protección. Se congela el único ganador antes de abrir ambos paneles confirmatorios.

## Confirmación

Se sortean 128 ligas principales y otras 128 de réplica. Cada diseño tiene cinco políticas emparejadas.

| Política | Decisión con archivo |
|---|---|
| R3 | Ejecuta exactamente el controlador histórico en su cadencia original |
| Siempre | Reactiva en toda oportunidad legal. Usa la misma valoración aprendida para escoger la víctima |
| Siempre al cambiar | Reactiva al ver una señal distinta. Dentro del bloque puede mantener la rama o seguir la propuesta de R3 |
| Sin reactivar | Utiliza el mismo selector, fichas y veto a operaciones históricas, con la acción de despertar deshabilitada |
| Selectiva | Elige si despertar y qué residente debe ceder su lugar |

El último control funcional permite atribuir el resultado adicional a tener acceso al archivo. El control que siempre despierta al cambiar ofrece una alternativa sencilla que evita intercambios repetidos durante el mismo bloque.

En cada retorno se mide el acierto natural antes y después de decidir a cero partidas. Se repiten exámenes congelados en 24 mapas nuevos desde ambos asientos a 0, 4, 16, 32, 64 y 96 partidas y se conserva la probabilidad exacta sobre las cuatro flechas después de cada encuentro. Una habilidad se considera adquirida a partir de 75 % en la primera presentación. Recuperar significa llegar al acierto original menos 3 puntos. Al llegar, una sola lectura exacta cuenta como recuerdo inmediato. Una vez iniciada la práctica se requieren tres lecturas consecutivas y se cuenta la última. Se informan censura a 96, porcentajes acumulados y tiempo restringido, asignando 96 a los casos pendientes. En ambos retornos un organismo recién nacido enfrenta las mismas instantáneas de rivales y tableros que el veterano. Su práctica se contabiliza aparte.

Se calculan los cambios sobre todas las habilidades anteriores, las que servía específicamente el residente desplazado y el rendimiento conjunto de A/B/C al finalizar cada bloque de retorno. Se conservan los identificadores, las rutas, los daños instantáneos, el efecto sobre la habilidad objetivo y los checkpoints. La pregunta sobre conservación de la primera regla se informa por separado.

La unidad de inferencia es la liga. Los intervalos percentiles del 95 % usan 10 000 remuestreos emparejados, preservando los dos jugadores y ambos retornos. La comparación de tiempos y probabilidades de recuperación entre métodos usa habilidades adquiridas por ambos. Para recomendar el selectivo frente a R3, en cada panel se requiere un límite inferior positivo en acierto de llegada, recuerdo inmediato y partidas ahorradas, y superior a −3 puntos en la diferencia de media final A/B/C. Para atribuir beneficio al acceso se exige además ventaja positiva de llegada frente a la ablación en ambos paneles. La superioridad sobre despertar siempre y sobre despertar al cambiar se examina por separado. Se publican los costes para las otras habilidades incluso cuando el rendimiento final cumple el margen. Son criterios para esta familia de reglas y esta capacidad física.
