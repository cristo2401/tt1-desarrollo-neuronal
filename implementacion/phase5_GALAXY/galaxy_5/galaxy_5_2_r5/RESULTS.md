# GALAXY.5.2-R5 · Qué generaliza al aprender a escribir

**El escritor aprendió a retener el contraste en geometrías nuevas sobre canales conocidos. El cambio simultáneo de geometría y canal dejó la respuesta nativa en el azar.** En ese desenlace principal, la combinación obtuvo 50,33 % frente a 49,98 % del original, una ganancia de +0,35 puntos porcentuales (IC 95 % de −0,46 a +1,17). Trece de 24 receptores ganaron y once perdieron. El criterio previo de adopción quedó incumplido. [Protocolo](PROTOCOL.md) · [Resumen sellado](artifacts/summary.json)

## Respuesta del propio organismo después de un distractor

Las cuatro condiciones entrenaron en los mismos receptores y episodios con un estado de 48 componentes. Cada columna de evaluación usa 512 pares nuevos por receptor. El GRU es el control convencional. La señal invierte un patrón equilibrado de signos en una cuadrícula de ocho celdas.

| Ruta | Geometría y canal conocidos | Geometría nueva | Canal nuevo | Ambos nuevos |
|---|---:|---:|---:|---:|
| Original | 50,05 % | 49,89 % | 50,04 % | 49,98 % |
| Escritura espacial aprendida | 76,55 % | 76,86 % | 50,32 % | 50,54 % |
| Compuerta de retención | 50,10 % | 49,85 % | 50,02 % | 50,15 % |
| Escritura y compuerta | 77,31 % | **77,64 %** | 50,21 % | **50,33 %** |
| GRU | 74,20 % | 74,43 % | 49,80 % | 50,21 % |

Con geometría nueva y canal conocido, la combinación mejoró sobre el original en los 24 receptores. La ganancia media fue **+27,75 pp** (IC 95 % descriptivo de +26,72 a +28,75). La escritura sola aportó +26,98 pp y añadir la compuerta al escritor aportó +0,78 pp (de +0,21 a +1,28). Al prolongar la demora a cuatro pasos, la combinación mantuvo 74,13 %, el escritor solo 73,58 % y el original 49,89 %. Los mismos modelos afrontaron ambas demoras. [Comparaciones pareadas](analysis/verification.json) · [Resultados por demora](artifacts/summary.json)

![Exactitud nativa de los cuatro mecanismos y lectura de la memoria ante canales y geometrías nuevos](analysis/resultados.png)

La primera celda tenía la misma función de referencia en las 21 geometrías de ajuste y las 14 reservadas. Los 24 escritores conjuntos asignaron su mayor peso espacial absoluto a esa celda. Aprendieron una regularidad que efectivamente servía fuera del conjunto de patrones entrenados. Falta comprobar qué pasa si se mueve la referencia, cambia el tamaño de la cuadrícula o se necesita una relación espacial sin celda fija.

En la condición primaria de doble novedad, los efectos marginales factoriales fueron +0,37 pp para el escritor (IC 98,33 % de −0,50 a +1,20) y −0,02 pp para la compuerta (−0,32 a +0,28). La interacción fue −0,39 pp (−0,81 a +0,05). Estos tres intervalos incluyen cero. Conservar el escritor como control positivo en la próxima investigación es compatible con mantener cerrado el criterio de adopción general.

## Qué explica la caída en canales nuevos

En la doble novedad, un lector diagnóstico ajustado sobre ejemplos etiquetados independientes del nuevo dominio alcanzó **72,42 %** al leer el estado recién escrito de la combinación y **70,90 %** después del distractor. La respuesta nativa fue 50,33 %. Una parte de la señal seguía en memoria y era aprovechable con supervisión del nuevo dominio. El lector del organismo había aprendido con los canales 0–31 y fue evaluado con la señal en los canales 40–46. El lector técnico que identifica el canal por energía y conoce la convención del patrón alcanzó 100 % en el panel primario. [Controles de memoria y observabilidad](artifacts/summary.json)

En un panel adicional, se mantuvieron pesos, geometría, etiqueta y magnitud, y se permutaron las coordenadas de canal en todo el episodio. Llevar los siete canales reservados a siete posiciones conocidas elevó la respuesta nativa de **50,55 % a 77,37 %**, una ganancia pareada de +26,82 pp (IC 95 % descriptivo de +25,76 a +27,78). Rotar esos siete canales entre sí mantuvo 50,46 %. Estos resultados localizan una dependencia del sistema en el índice físico del canal. La permutación actúa sobre toda la entrada y deja abierta su atribución a un peso o capa específicos. [Intervenciones y resultados por receptor](mechanism_artifacts/results.json)

Con geometría nueva y canal conocido, apagar sólo el escritor aprendido al presentar la señal redujo la combinación de 77,85 % a 49,97 % en ese panel adicional. Forzar la actualización completa sólo durante el distractor redujo el resultado a 76,38 %. Son dos intervenciones distintas sobre los mismos pesos. La compuerta realizó en promedio un 80,31 % de actualización al escribir y un 77,40 % durante el distractor, consistente con una protección temporal modesta para la topología elegida. [Definición de las intervenciones](MECHANISMS.md)

## Conservación, coste e integridad

A se conservó en **95,91 %** y SET en **100,00 %**. Los logits de ambas tareas coincidieron exactamente antes y después de GRID para las cuatro condiciones de los 24 receptores. Es conservación bajo rutas privadas y cuerpo protegido. Al borrar el estado justo antes de responder en el panel primario se obtuvo 50 % exacto en todas las condiciones. Intercambiar el estado entre gemelos intercambió sus predicciones. Conteos externos (`artifacts/test`, archivo histórico)

Se recuperaron tres programas distintos de los bancos de entrenamiento de R3. Sobre seis organismos de desarrollo, las exactitudes CAL promediadas entre brazos fueron 50,44 %, 50,01 % y 56,19 %. Se fijó el tercero para todos los receptores finales. La evidencia se refiere a esa topología, que ya combina entrada y estado previo. El efecto marginal de la nueva compuerta podría variar en programas con otra dinámica de actualización. [Banco y procedencia](artifacts/library.json) · [Decisión anterior al test](artifacts/choice.json)

Se completaron **252 ajustes, 173.568 actualizaciones y 11.108.352 presentaciones**, incluidas repeticiones, en el entorno Mamba sobre la RTX 5090. Cada ruta GRID factorial almacena 2.620 parámetros contando el cuerpo compartido y los coeficientes enmascarados, con 48 escalares de estado activo. El escritor añade ocho coeficientes posicionales centrados y la compuerta 49 coeficientes. El presupuesto de datos y actualizaciones fue idéntico. El GRU convencional almacena 4.690 parámetros y usa cuatro escalares de estado. La selección se cerró en desarrollo y los checkpoints se sellaron antes de TEST. Se verificaron los manifiestos heredados y se repitieron **96 evaluaciones primarias** desde checkpoints individuales, con cero diferencias en conteos respecto de la ejecución vectorizada. [Verificación independiente](analysis/verification.json)

## Siguiente decisión

Mantendría el escritor espacial como referencia y concentraría la próxima prueba en la interfaz de canales. Compararía la ruta actual con una lectura que aplique los mismos pesos a cada canal antes de agregarlos. Incluiría como control la permutación fija de canales que ya recuperó la respuesta. Evaluaría en un nuevo conjunto reservado tanto el rendimiento sin etiquetas como cuántos ejemplos necesita una adaptación pequeña para aprovechar la señal que ya conserva el estado. La compuerta puede mantenerse como ablación secundaria.
