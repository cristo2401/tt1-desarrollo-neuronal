# ¿Cuándo conviene ensanchar la red?

CIFAR-100 contiene imágenes RGB de 32 × 32 de 100 categorías, con 50.000 imágenes de entrenamiento y 10.000 de examen. Este experimento aplana la imagen en 3.072 entradas y parte con una capa oculta de ocho neuronas. El azar uniforme acierta el 1 %. [Descripción de CIFAR-100 y descarga oficial](https://www.cs.toronto.edu/~kriz/cifar.html)

## Protocolo

De las 50.000 imágenes de entrenamiento se destinan 40.000 a actualizar pesos, 5.000 al desarrollo y 5.000 a validación. Las particiones son estratificadas, con semilla 20260820. La normalización se estima sobre las 40.000 imágenes de práctica. Cada condición entrena 12.000 pasos de 512 imágenes con la semilla asignada. El controlador considera, cada 100 pasos, el progreso de la pérdida de desarrollo, el subajuste, la diferencia entre entrenamiento y desarrollo y el rango de la representación. Exige que la presión persista y que haya recursos disponibles. En estas cinco vidas la intervención aceptada fue ensanchar la capa. [Controlador](../../implementacion/phase3_5/src/neurodev_phase35/control/capacity_controller.py) · [Configuración exacta](../../implementacion/phase3_5/configs/multidomain/cifar100.yaml)

| Condición | Qué controla | Acierto balanceado final | Ventaja adaptativa (pp, IC 95 %) |
|---|---|---:|---:|
| Adaptativa | Decide cuándo ensancharse | 23,72 % | Referencia |
| Fija pequeña | Ocho neuronas durante toda la vida | 12,61 % | +11,11 [10,10 a 12,13] |
| Fija de igual tamaño final | Desde el inicio tiene el ancho final alcanzado por su pareja | 21,45 % | +2,27 [0,47 a 4,07] |
| Fija de cómputo comparable | Se elige el tamaño fijo que aproxima los MAC totales de su pareja | 19,79 % | +3,93 [3,20 a 4,67] |
| Mismos aumentos, otro calendario | Repite la secuencia anatómica con otros pasos y el presupuesto emparejado | 22,05 % | +1,67 [1,00 a 2,33] |

La unidad estadística es la semilla (4101–4105). Cada intervalo se calcula sobre cinco diferencias emparejadas usando la distribución t con cuatro grados de libertad. Cuatro redes llegaron a 512 neuronas y una a 256. La red de igual tamaño final obtuvo una media mayor en el área bajo la curva de validación durante el entrenamiento (0,232 frente a 0,178). El balance entre rapidez inicial y acierto final importa para interpretar la ventaja. El estudio de poda de una CNN con un resultado cercano al 40 % usa otra arquitectura y otra partición. [Estudio de poda](../poda_por_dano/README.md)

## Reproducir desde la raíz

```bash
python experimentos/crecimiento_cifar100/reproducir.py
python experimentos/crecimiento_cifar100/examinar_pesos.py
python experimentos/crecimiento_cifar100/entrenar.py una
python experimentos/crecimiento_cifar100/entrenar.py completo
```

El primer comando requiere el entorno de análisis. Los otros tres requieren un entorno de modelos. Para utilizar una descarga existente se puede añadir `--archivo-cifar /ruta/cifar-100-binary.tar.gz` a los comandos de examen o entrenamiento. El examen de pesos usa el checkpoint original de la semilla 4101, con 1.624.676 parámetros. En las 10.000 imágenes acertó 2.344 (23,44 %). Los pesos se cargan en CPU por defecto.

[Registros de examen originales](registros.json) · [Trayectorias originales](trayectorias.json) · [Resultados de los 25 reentrenamientos](../../resultados/crecimiento_cifar100/replica_5090.json) · [Instalación y archivos de salida](../../documentacion/reproducibilidad.md)

## Durante el entrenamiento

El nuevo gráfico contrasta la curva de validación y el cómputo acumulado de la adaptativa con los dos controles fijos emparejados por tamaño final o por cómputo. Las 625 mediciones proceden de los `summary.json` de las 25 vidas originales a intervalos de 500 pasos. La última validación y el examen oficial tienen imágenes distintas. [Figura](../../resultados/galeria/cifar100_crecimiento.png) · [Filas originales por paso y semilla](validacion_por_paso.csv)

## Comprobar un entrenamiento propio

Después de completar las 25 vidas, esta orden contrasta la identidad del examen, el acierto, el acierto balanceado, la F1 macro y los pasos de crecimiento con la referencia. Termina con un código de error si encuentra una discrepancia. Con otro dispositivo puedes consultar las diferencias en las tablas que guardó tu entrenamiento.

```bash
mamba run -n tt1-analisis python experimentos/crecimiento_cifar100/reproducir.py --verificar-entrenamiento salidas/crecimiento_cifar100/cuda
```
