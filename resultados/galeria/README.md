# Galería de resultados

Nueve figuras de la investigación, con los datos y el código para volver a generarlas en CPU. El PDF reúne las nueve páginas en formato vectorial. Las imágenes PNG se pueden incorporar por separado a una presentación. [Descargar el PDF](figuras.pdf) · [Generador](../../experimentos/figuras/generar.py)

## ¿Por qué aparecen un 23,72 % y un 70,78 % en CIFAR-100?

La **red densa que crece** recibió la imagen como un vector de 3.072 valores RGB. Empezó con ocho neuronas ocultas y se entrenó para estudiar cuándo conviene ampliar esa capa. Su acierto final fue **23,72 %** en el examen oficial, frente a **21,45 %** al entrenar desde el principio una red fija del mismo tamaño final.

El **clasificador de solo bloques** usó parches y pesos compartidos. El **híbrido** añadió un extractor convolucional residual. En los protocolos visuales también cambian la receta, el tamaño y la duración del entrenamiento respecto del estudio denso. La tabla usa las mismas 10.000 imágenes oficiales en todos los casos. Cada porcentaje es la media de cinco entrenamientos individuales. [Datos por semilla](cifar100_por_semilla.csv)

| Protocolo y modelo | Una vista | Imagen y espejo |
|---|---:|---:|
| Crecimiento denso, 12.000 pasos | 23,72 % | — |
| CNN convencional compacta, 18 épocas | 59,38 % | — |
| Solo bloques compartidos, 100 épocas | 46,70 % | 48,84 % |
| CNN residual con bloques, 100 épocas | 69,20 % | 70,78 % |
| Misma CNN residual con identidad, 100 épocas | 69,14 % | 70,67 % |

Una vista corresponde a la imagen original. La evaluación con espejo promedia los logits de la imagen y su reflejo antes de elegir una de las cien clases. Las celdas con raya corresponden a modos que el protocolo no evaluó.

![Acierto a una vista de las redes densas, compactas, de solo bloques y de parches o convoluciones. Los puntos individuales corresponden a semillas.](cifar100_arquitecturas.png)

### Crecimiento y coste

La fija de tamaño final tomó ventaja temprano. La red adaptativa la alcanzó hacia el último tercio del entrenamiento y terminó por delante en el examen. Desarrollarse gradualmente consumió **7,94 billones de operaciones de multiplicación y acumulación (MAC)** de media, frente a **26,94** con el ancho final desde el inicio. El control fijo de cómputo comparable consumió **7,95** y obtuvo **19,79 %** en el examen. La curva usa la partición de validación tomada durante la práctica. [625 mediciones de validación y cómputo](../../experimentos/crecimiento_cifar100/validacion_por_paso.csv) · [Examen y tabla de controles](../crecimiento_cifar100/comparacion.csv) · [Ancho por semilla](../crecimiento_cifar100/crecimiento.png)

![Curvas de validación cada 500 pasos para tres condiciones y cómputo acumulado por semilla.](cifar100_crecimiento.png)

### El aporte de los bloques cambia con la arquitectura

El control de identidad mantiene el mismo cuerpo, las proyecciones y el presupuesto, y se entrena desde cero. Con imagen y espejo, el programa de bloques sumó **+0,11 pp** al cuerpo convolucional, con un IC del 95 % entre **−0,77 y +0,99**. Su ventaja en este cuerpo sigue siendo incierta. En la arquitectura de parches, aportó **+2,58 pp** (IC **+1,14 a +4,02**, tres semillas). Los intervalos describen la variación entre las semillas emparejadas en esta partición. [Diferencias e intervalos en CSV](cifar100_aporte.csv) · [Examen con los controles entrenados](../../experimentos/diccionario_visual/examen_hibrido.json)

![Diferencia por semilla entre usar el programa de bloques y entrenar con identidad, para CNN residual y parches.](cifar100_aporte_bloques.png)

### El promedio oculta diferencias entre clases

Para acertar se exige la etiqueta fina, por ejemplo, acertar *baby* o *woman* dentro de la familia de personas. Con una vista, el modelo de solo bloques acertó **28,04 %** dentro de *personas* y **63,36 %** en *paisajes naturales*. El gráfico incluye las veinte familias. El CSV permite revisar las cien clases con una y dos vistas. Los cálculos parten de los vectores de predicción de cinco modelos por arquitectura, sobre las mismas imágenes. [Acierto de las 100 clases](cifar100_por_clase.csv) · [Clases y familias oficiales](../../experimentos/diccionario_visual/clases_cifar100.csv)

![Acierto en cada una de las 20 familias de CIFAR-100 con solo bloques y con el híbrido convolucional.](cifar100_familias.png)

## Poda, archivo y herencia

### Dosis de poda

En Fashion-MNIST, la dosis elegida por validación retiró el 25 % de las neuronas de cada capa y redujo los parámetros de **535.818 a 377.290**. El acierto pasó de **88,67 % a 88,73 %**. En la CNN con ramas de CIFAR-100, la primera dosis positiva ya excedió la pérdida tolerada en varias semillas. Allí se eligió **0 %**. Ese segundo examen es interno, con 5.000 imágenes, y parte de 40,48 % en las redes reconstruidas. [Diseño y registros del estudio de poda](../../experimentos/poda_por_dano/README.md)

![Acierto de dos arquitecturas al retirar unidades según daño o al azar. El rombo señala la dosis elegida en validación.](poda.png)

### Reactivar una rama

Al volver a una regla de la arena de flechas, la política con acceso al archivo acertó **91,37 %** antes de practicar, frente a **45,57 %** sin reactivación en el panel principal. La réplica registró **90,63 %** y **45,26 %**. El tiempo restringido para recuperar el nivel previo bajó de **39,1 a 8,0 partidas** en el principal. [512 retornos por panel y condición](../../experimentos/reutilizacion_de_ramas/README.md)

![Acierto inmediato y partidas necesarias para recuperar en cada panel de ligas.](reactivacion.png)

### Heredar y mutar reglas

Los dos grupos de hijos desarrollaron ramas propias. El contraste en aprendizaje durante el juego fue **+0,77 puntos** a favor de los mutantes, con un intervalo simultáneo del 95 % entre **−0,40 y +1,95**. Cada punto representa una de las 16 corridas. [Desarrollo de los descendientes](../../experimentos/herencia_y_memoria/README.md)

![Eventos de crecimiento y poda en los descendientes, con diferencias por corrida entre heredar una copia y dos mutaciones.](herencia.png)

## Aprendizaje continuo y organismo actual

### Aprender, recordar y volver a practicar

Al volver a ocho tareas con los pesos congelados, la red dinámica conservó **57,26 %** y la fija **56,02 %** en el panel principal. La diferencia fue **+1,23 pp** (IC del 95 % de **−0,09 a +2,83**). Ajustar cada tarea elevó su acierto localmente. Al evaluar de nuevo las ocho juntas al final, el promedio de la dinámica fue **56,94 %**. [Mediciones por tarea y panel](../../experimentos/herencia_y_memoria/aprendizaje_continuo.json)

![Resultados de la red dinámica y la fija en cuatro momentos del aprendizaje continuo, en el principal y en la réplica.](aprendizaje_continuo.png)

### Una vida completa

La franja superior indica la regla practicada en cada bloque. En esta vida, A terminó en **98,90 %**, B en **92,05 %** y C en **6,97 %**. El ejemplo muestra cómo una medición final alta en una tarea puede coexistir con una pérdida fuerte en otra. Se puede cargar el mismo organismo y continuar su práctica. [Pesos, entorno y comandos](../../organismo_actual/README.md) · [Calendario de la vida](../../organismo_actual/calendario.csv)

![Evolución de las tres reglas a lo largo de una vida de 912 partidas, con la regla practicada en cada bloque.](vida_en_la_arena.png)

## Regenerar la galería

Desde la raíz del clon, ejecuta estas órdenes con Mamba.

```bash
mamba env create -f entorno/analisis.yml
mamba run -n tt1-analisis python experimentos/figuras/generar.py
```

El comando escribe el PDF, nueve PNG y tres CSV en `salidas/galeria/`. Utiliza únicamente los registros y predicciones incluidos. En el análisis por clase comprueba el hash de las predicciones y reproduce los aciertos por semilla antes de dibujar. Para repetir la inferencia de los pesos sobre las imágenes oficiales también se puede cargar cualquiera de los dos clasificadores. [Guía de los clasificadores visuales](../../experimentos/diccionario_visual/README.md)
