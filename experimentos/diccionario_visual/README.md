# Un clasificador de CIFAR-100 construido con bloques

Este modelo agrupa los píxeles RGB en parches de 4 × 4. Encadena 675 programas compuestos con operaciones del diccionario GRID y comparte pesos entre posiciones. Los programas contienen 518.400 parámetros y la lectura lineal final contiene 81.600. El cableado y las composiciones candidatas fueron decisiones de diseño. Los pesos se aprendieron desde cero y la variante se eligió en validación.

| Evaluación sobre 10.000 imágenes | Una vista | Imagen y espejo |
|---|---:|---:|
| Modelo compartido, media de cinco semillas | 46,70 % | 48,84 % |
| Checkpoint publicado, semilla 601032 | 46,70 % | 49,16 % |
| Control lineal compartido, media de tres semillas | 17,79 % | 17,84 % |

La variante conserva una señal entre bloques de **una misma imagen**. Los resultados de este clasificador y los del experimento de crecimiento denso corresponden a procedimientos de entrenamiento distintos. El clasificador permite probar qué puede hacer una composición concreta del diccionario.

```bash
mamba run -n tt1-modelos python experimentos/diccionario_visual/clasificar.py
mamba run -n tt1-modelos python experimentos/diccionario_visual/clasificar.py --imagen foto.jpg
mamba run -n tt1-cuda python experimentos/diccionario_visual/clasificar.py --examen --dispositivo cuda
python3 experimentos/comparar.py diccionario
```

El primer comando genera una entrada sintética para comprobar la carga. El segundo devuelve las cinco clases más probables para una imagen propia. Con CIFAR-100 descargado también se puede usar `--indice-cifar 0`. La inferencia de dos vistas promedia los logits de la imagen y su reflejo. En un entorno recién instalado, el comando de examen en la 5090 reprodujo 4.670 aciertos a una vista y 4.916 a dos vistas.

[Pesos entrenados](pesos_cifar100.pt) · [Exámenes por semilla](examen.json) · [Modelo y bloques compartidos](../../implementacion/phase5_GALAXY/galaxy_5/galaxy_5_2_r2/cifar100_solo_diccionario/red_pura.py) · [Diccionario de origen](../../implementacion/phase5_GALAXY/galaxy_5/galaxy_5_2_r2/artifacts/learned/library.json)

## Comparación con un híbrido convolucional

El híbrido utiliza convoluciones residuales 3 × 3 y un programa del diccionario sobre una cuadrícula. Mantiene 600.000 parámetros totales. El examen oficial de cinco semillas dio **69,20 %** a una vista y **70,78 %** con espejo. Al entrenar el mismo cuerpo con identidad en lugar del programa se obtuvieron **69,14 %** y **70,67 %**. La ventaja emparejada del programa con espejo fue +0,11 pp (IC del 95 % de −0,77 a +0,99). El cuerpo alternativo de parches ganó +2,58 pp frente a su propio control con espejo en tres semillas. [Figura con los controles](../../resultados/galeria/cifar100_aporte_bloques.png) · [Examen histórico del híbrido](examen_hibrido.json) · [Examen anterior de 18 épocas](examen_18_epocas.json)

La opción `--modelo hibrido` carga el checkpoint de la semilla 601033, seleccionada en validación antes del examen. En la 5090 se verificaron **6.926/10.000** aciertos a una vista y **7.078/10.000** con espejo. El valor predeterminado, `--modelo bloques`, sigue cargando el clasificador de solo bloques de la semilla 601032. Se admiten `--imagen`, `--indice-cifar` y `--examen` para ambos modelos.

```bash
mamba run -n tt1-cuda python experimentos/diccionario_visual/clasificar.py --modelo hibrido --examen --dispositivo cuda
mamba run -n tt1-modelos python experimentos/diccionario_visual/clasificar.py --modelo hibrido --imagen foto.jpg
```

[Pesos del híbrido](pesos_hibrido_cifar100.pt) · [Predicciones de los modelos de solo bloques](predicciones_bloques.npz) · [Predicciones del estudio híbrido](predicciones_hibrido.npz) · [Acierto por clase y modelo](../../resultados/galeria/cifar100_por_clase.csv)

En la tarea sintética de cuadrícula se compararon programas de primitivas, una biblioteca aprendida y una biblioteca de control, además de un modelo recurrente y modelos con una ventana de observaciones. Este examen mide el efecto de la composición y de la información temporal disponible. [Resultados de la cuadrícula, incluidos los problemas con cuatro pasos de retraso](examen_ventana_cuadricula.json)
