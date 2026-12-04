# Desarrollo estructural de redes neuronales

¿Puede una red decidir cuándo le conviene crecer, qué capacidad puede reutilizar y qué puede retirar sin olvidar? Este proyecto de INF396 estudia esas decisiones durante la vida de una red y qué reglas de desarrollo pueden heredar sus descendientes.

**Informe final de INF396.** [Leer el PDF](informe/informe_final_inf396.pdf) · [Compilar el informe y regenerar las figuras](informe/README.md) · [Fuentes LaTeX y bibliografía](informe/final/)

En el experimento de crecimiento, cinco redes densas empezaron con ocho neuronas ocultas. En el examen oficial de CIFAR-100 alcanzaron **23,72 %** de acierto balanceado medio. Una red fija con el mismo tamaño final alcanzó **21,45 %**. La ventaja emparejada fue **2,27 puntos porcentuales** (IC del 95 % de 0,47 a 4,07). Son modelos que parten con una restricción deliberada de capacidad. El resultado se refiere al acierto final de este entrenamiento. [Protocolo y controles](experimentos/crecimiento_cifar100/README.md)

En clasificación visual, el **diccionario de solo bloques** alcanzó **46,70 %** a una vista y el **híbrido convolucional con bloques** alcanzó **69,20 %** con el mismo examen de 100 clases. Con imagen y espejo llegaron a **48,84 %** y **70,78 %**. El control convolucional con identidad obtuvo **70,67 %** con espejo. La ventaja adicional de los bloques en esa CNN quedó incierta. [Resultados, presupuestos y controles](resultados/galeria/README.md)

![Acierto a una vista por modelo y semilla, agrupado por protocolo de entrenamiento en CIFAR-100.](resultados/galeria/cifar100_arquitecturas.png)

La galería reúne **nueve figuras** sobre CIFAR-100, poda, reactivación de ramas, herencia y aprendizaje continuo. Incluye datos por semilla y por clase para reutilizar las figuras en una presentación. [Ver la galería](resultados/galeria/README.md) · [Descargar las nueve figuras en PDF](resultados/galeria/figuras.pdf) · [Ver cuándo crecieron las cinco redes](resultados/crecimiento_cifar100/crecimiento.png)

[Pruebas de la entrega desde un clon de GitHub](documentacion/pruebas.md)

## Empezar

Necesitas Git y Mamba. Los entornos instalan Python 3.12 y las bibliotecas. Para recalcular las figuras basta una CPU. El entrenamiento admite CPU o una GPU NVIDIA compatible con CUDA 13. [Instalar Mamba con Miniforge](https://github.com/conda-forge/miniforge) · [Entornos y hardware](documentacion/reproducibilidad.md#entorno-y-hardware)

Desde una terminal, clona el repositorio y entra en él.

```bash
git clone https://github.com/cristo2401/tt1-desarrollo-neuronal.git
cd tt1-desarrollo-neuronal
```

**1. Recalcular la tabla y el gráfico en un notebook o PC.** Requiere CPU. Lee 25 observaciones ya incluidas y las trayectorias de crecimiento. Funciona sin descargar imágenes ni instalar PyTorch.

```bash
mamba env create -f entorno/analisis.yml
mamba run -n tt1-analisis python experimentos/crecimiento_cifar100/reproducir.py --verificar-replica
mamba run -n tt1-analisis python experimentos/figuras/generar.py
```

Se crean `comparacion.csv`, `por_semilla.csv` y `crecimiento.png` en `salidas/crecimiento_cifar100/publicado/`. La galería se regenera en `salidas/galeria/`. El primer CSV contiene las medias y los intervalos. El segundo muestra cada semilla. [Tabla publicada](resultados/crecimiento_cifar100/comparacion.csv)

**2. Entrenar una red y observar cuándo crece.** Para una GPU NVIDIA compatible con CUDA 13, crea el entorno de modelos y ejecuta una semilla. El primer entrenamiento descarga CIFAR-100 del servidor de sus autores, verifica los archivos y prepara los conjuntos de datos.

```bash
mamba env create -f entorno/modelos-cuda.yml
mamba run -n tt1-cuda python experimentos/crecimiento_cifar100/entrenar.py una
```

En la semilla 4101 el primer aumento ocurrió en el paso 2.400. La capa pasó de 8 a 16 neuronas y terminó con 512 en el paso 9.500. El programa imprime los cambios y la ruta del checkpoint. En un equipo sin esa GPU, crea el entorno de CPU con `mamba env create -f entorno/modelos-cpu.yml` y usa `mamba run -n tt1-modelos` en lugar de `mamba run -n tt1-cuda`. Quien ya tenga el entorno de investigación puede usar `mamba run -n ml-repro-pytorch`. [Hardware y tiempos medidos](documentacion/reproducibilidad.md)

**3. Repetir el experimento completo.** Desde el mismo entorno, el siguiente comando entrena cinco semillas con cinco condiciones por semilla. Reutiliza los entrenamientos completos que encuentre en el mismo dispositivo. Al finalizar, evalúa las 25 redes sobre las 10.000 imágenes oficiales y muestra la discrepancia máxima respecto de los registros publicados.

```bash
mamba run -n tt1-cuda python experimentos/crecimiento_cifar100/entrenar.py completo
```

## Probar redes ya entrenadas

| Qué quieres probar | Comando desde la raíz con el entorno `tt1-modelos` activo |
|---|---|
| Cargar el organismo de arena en su partida 912 y verificar la trayectoria desde la partida 256 | `python organismo_actual/demostrar.py --verificar-trayectoria` |
| Continuar esa vida durante ocho partidas de la regla C y medir qué cambia en A, B y C | `python organismo_actual/demostrar.py --tarea C --practicar 8` |
| Examinar en CPU los pesos de la red que creció desde ocho neuronas | `python experimentos/crecimiento_cifar100/examinar_pesos.py` |
| Clasificar una fotografía con el diccionario de 600.000 parámetros | `python experimentos/diccionario_visual/clasificar.py --imagen foto.jpg` |
| Repetir el examen del híbrido de 600.000 parámetros sobre las 10.000 imágenes de CIFAR-100 | `python experimentos/diccionario_visual/clasificar.py --modelo hibrido --examen` |

El organismo de arena conserva pesos, genoma, rutas y estado de la poda. Los tres checkpoints de visión corresponden a la red densa que crece, al diccionario de solo bloques y al híbrido convolucional con diccionario. Cada uno tiene su propio protocolo. [Organismo actual](organismo_actual/README.md) · [Diccionario visual](experimentos/diccionario_visual/README.md)

## Obtener los datos

El entrenamiento principal descarga y verifica CIFAR-100 automáticamente. Para los otros experimentos, la guía indica cómo obtener los corpus de imágenes, los textos de 20 Newsgroups y las señales de UCI HAR. La arena de flechas y el duelo de balizas generan sus partidas por código. El clon incluye los pesos, los registros y las predicciones que permiten verificar los resultados en CPU. [Fuentes de datos y comandos de preparación](documentacion/reproducibilidad.md#datos-y-salidas)

## Experimentos y materiales

| Pregunta | Dónde encontrar el experimento |
|---|---|
| ¿Cuándo compensa ensanchar una capa? | [Crecimiento en CIFAR-100](experimentos/crecimiento_cifar100/README.md) |
| ¿Cuántos parámetros se pueden retirar? | [Poda por daño en Fashion-MNIST y CIFAR-100](experimentos/poda_por_dano/README.md) |
| ¿Qué se recuerda al reactivar una rama? | [Retornos emparejados en la arena de flechas](experimentos/reutilizacion_de_ramas/README.md) |
| ¿Qué aprende una composición de bloques? | [Diccionario de bloques en CIFAR-100](experimentos/diccionario_visual/README.md) |
| ¿Cómo cambian los hijos? ¿Qué se conserva entre tareas? | [Herencia y aprendizaje continuo](experimentos/herencia_y_memoria/README.md) |

Para consultar las cuatro comparaciones complementarias basta con `python3 experimentos/comparar.py`. El comando usa la biblioteca estándar. [Mapa del código por pregunta de investigación](implementacion/README.md) · [Entornos, datos y verificación](documentacion/reproducibilidad.md) · [Informe parcial en PDF](informe/entrega_parcial_inf396.pdf) · [Fuente del informe parcial](informe/main.tex)
