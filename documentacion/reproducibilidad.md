# Reproducir los resultados

Los comandos se ejecutan desde la raíz del clon. Hay tres niveles de comprobación y un punto de entrada adicional para interrogar al organismo de arena. [Guía de inicio](../README.md)

| Objetivo | Qué se calcula en tu equipo | Qué necesitas |
|---|---|---|
| Recalcular la evidencia | Dos CSV y una figura a partir de 25 evaluaciones y cinco trayectorias | Python 3.12 y Matplotlib. CPU, sin descargar datos |
| Entrenar una vida | 12.000 pasos desde ocho neuronas. Se registran decisiones y pesos finales | Entorno de modelos, CIFAR-100. CPU o GPU |
| Repetir la comparación | 25 entrenamientos, cinco condiciones en cada semilla, seguidos de un examen común | Mismo entorno. GPU recomendable |
| Seguir una vida del organismo actual | Se restauran sus pesos y reglas. Se pueden reproducir sus últimas 656 partidas o practicar otras nuevas | Entorno de modelos en CPU. Datos de arena incluidos |

## Entorno y hardware

Los archivos de Mamba crean entornos separados. Cada archivo declara Python y las dependencias que usa su punto de entrada. [Análisis ligero](../entorno/analisis.yml) · [Modelos en CPU](../entorno/modelos-cpu.yml) · [Modelos en GPU](../entorno/modelos-cuda.yml) · [Instalación de Mamba con Miniforge](https://github.com/conda-forge/miniforge)

La referencia GPU se ejecutó en Linux con una RTX 5090, Python 3.12.13, PyTorch 2.13.0+cu130, CUDA 13.0, NumPy 2.5.2, scikit-learn 1.9.0 y Matplotlib 3.11.1. El archivo de GPU instala la distribución cu130 de PyTorch y requiere un controlador NVIDIA compatible. El programa, en modo automático, usa CUDA si hay al menos 10 GiB libres al comenzar. El protocolo científico mantiene una reserva de 8 GiB. Para forzar un dispositivo se admite `--dispositivo cpu` o `--dispositivo cuda`. En un entorno previamente creado, puedes comprobar la instalación ejecutando lo siguiente.

```bash
mamba run -n tt1-cuda python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

La semilla 4101 tardó **16,4 segundos** de entrenamiento y los 25 entrenamientos sumaron **411 segundos** en la 5090 usada para esta edición. A eso se añade instalar dependencias, descargar los datos, preparar la partición, construir los controles y evaluar el examen. La descarga oficial ocupa unos 161 MiB. Conviene tener 2 GiB libres para datos preparados, registros y checkpoints, además del espacio que usa Mamba. [Tiempos de cada entrenamiento](../resultados/crecimiento_cifar100/ejecucion.json)

## Datos y salidas

CIFAR-100 se obtiene automáticamente cuando hacen falta sus imágenes. Se verifica el SHA-256 del archivo binario oficial (`58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec`) y de sus dos archivos internos. También se admite una copia local con `--archivo-cifar /ruta/cifar-100-binary.tar.gz`. Si ya se verificaron y extrajeron ambos binarios, se reutilizan. El entrenamiento construye las particiones desde los datos originales y usa exclusivamente el conjunto de entrenamiento para estimar la normalización. [Fuente de CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html) · [Descarga y comprobaciones](../experimentos/crecimiento_cifar100/datos.py)

Para reproducir otros experimentos, ejecuta desde la raíz sólo los comandos del corpus que necesites. Los dos primeros usan el entorno de modelos en CPU. Para elegir un único dataset de la segunda orden, pasa su identificador a `--datasets`.

```bash
mamba run -n tt1-modelos env PYTHONPATH=implementacion/phase1/src python implementacion/phase1/scripts/download_fashion_mnist.py --data-dir implementacion/phase1/data/fashion-mnist
mamba run -n tt1-modelos env PYTHONPATH=implementacion/phase1/src python implementacion/phase1/scripts/download_benchmark_suite.py --data-root implementacion/phase1/data --datasets mnist kmnist k49 cifar10 cifar100
```

El primer script descarga las prendas de Fashion-MNIST, verifica su integridad y registra la partición. El segundo obtiene las imágenes solicitadas y escribe un manifiesto de verificación. [Fashion-MNIST de Zalando](https://github.com/zalandoresearch/fashion-mnist) · [KMNIST y Kuzushiji-49](https://github.com/rois-codh/kmnist) · [Fuentes y verificaciones del descargador](../implementacion/phase1/scripts/download_benchmark_suite.py)

| Otras familias | Cómo obtener las entradas |
|---|---|
| Texto de 20 Newsgroups | Ejecuta `mamba run -n tt1-modelos python -c "from sklearn.datasets import fetch_20newsgroups; fetch_20newsgroups(subset='train', data_home='implementacion/phase3_5/data_multidomain/20newsgroups')"`. El preparador usa esa caché para construir los vectores de texto. [Descarga de scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html) |
| Señales de actividad UCI HAR | Descarga el ZIP de UCI. Dentro encontrarás `UCI HAR Dataset.zip`. Extrae ese segundo ZIP en `implementacion/phase3_5/data_multidomain/uci_har/extracted/`. Deben quedar allí las subcarpetas `UCI HAR Dataset/train` y `UCI HAR Dataset/test`. [Datos originales de UCI](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) |
| CartPole, Acrobot y juegos de arena | Gymnasium genera las transiciones de CartPole y Acrobot. Los simuladores del proyecto generan la arena de flechas y el duelo de balizas. El entorno de modelos instala Gymnasium. [Protocolo multidominio](../implementacion/phase3_5/docs/MULTIDOMAIN_PROTOCOL.md) · [Ejecutar la arena](../organismo_actual/README.md) |

Una vez descargado el corpus, esta orden prepara las particiones de texto. Sustituye `text20` por `har`, `k49lt` o `cifar100` para preparar otro escenario.

```bash
mamba run -n tt1-modelos env PYTHONPATH=implementacion/phase1/src:implementacion/phase3_5/src python -m neurodev_phase35.cli.prepare_multidomain --project-dir implementacion/phase3_5 --scenario text20 --execute
```

Los CSV y el gráfico recalculados desde los registros publicados quedan en `salidas/crecimiento_cifar100/publicado/`. El reentrenamiento escribe en `salidas/crecimiento_cifar100/cuda/` o `cpu/`. Cada vida completa tiene `summary.json`, los eventos y `final.pt`, que incluye modelo, optimizador, controlador, estado aleatorio y contador de pasos. El modo completo reanuda por **entrenamiento terminado**. Si se interrumpe una vida, esa condición vuelve a empezar. Los registros publicados y los nuevos resultados tienen carpetas distintas.

## Comprobaciones efectuadas

La verificación desde un clon nuevo incluye los comandos para repetir las pruebas de módulos, comprobar un entrenamiento de la 5090 y reconstruir el estado exacto de la arena en Linux. [Pruebas de la entrega](pruebas.md)

- Se compararon las 25 parejas `(semilla, condición)` entre la campaña original y el reentrenamiento en la 5090. Coincidieron acierto, acierto balanceado y F1 macro. Coincidieron también los pasos y tamaños de las cinco trayectorias adaptativas. Es una repetición con las mismas semillas. El comando de análisis con `--verificar-replica` contrasta los registros de ambas campañas en CPU. [Registros originales](../experimentos/crecimiento_cifar100/registros.json) · [Reentrenamiento](../resultados/crecimiento_cifar100/replica_5090.json)
- Se crearon entornos Mamba nuevos de análisis, CPU y CUDA. En CPU se recalculó la tabla, se examinó el checkpoint de crecimiento (2.344 aciertos en 10.000 imágenes) y se cargó el clasificador de bloques. Entrenar la semilla 4101 desde cero en el entorno CPU también terminó los 12.000 pasos. Llegó a 256 neuronas, frente a 512 en la referencia CUDA. El controlador toma decisiones a partir de magnitudes numéricas del entrenamiento. Sus decisiones pueden variar con el dispositivo y las bibliotecas. [Trayectoria de CPU y referencias de GPU](../resultados/crecimiento_cifar100/ejecucion.json)
- Desde un clon público sin credenciales, se descargó el archivo binario oficial y se entrenó la semilla 4101 con el entorno CUDA recién instalado. Coincidieron los seis pasos de crecimiento y todos los tensores entrenados con el checkpoint original. Sobre esa misma descarga se reprodujeron los 2.344 aciertos de la red densa y los 4.916 aciertos del diccionario con imagen y espejo. Pasaron también las ocho pruebas de anatomía, controlador de capacidad, checkpoints y planes de comparación.
- En la arena se verificaron los 164 exámenes, cinco intervenciones y la trayectoria de acciones y recompensas desde la partida 256 hasta la 912. En el entorno original se reprodujo bit a bit el estado terminal. El entorno CPU nuevo reprodujo todas las decisiones y el estado dentro de la tolerancia absoluta de `1e-9` en flotantes. [Cómo ejecutar ambos niveles de verificación](../organismo_actual/README.md)
- Para comprobar la integridad de los pesos, del registro de procedencia y de las mediciones distribuidas, ejecuta `sha256sum -c documentacion/SHA256SUMS` desde la raíz. [Huellas de los archivos](SHA256SUMS)
- En la auditoría de la entrega se compararon las 29 carpetas de investigación con el laboratorio. Se comprobaron 1.623 archivos Python, 139 scripts de shell y las configuraciones fuente. Tras restaurar dos configuraciones de GALAXY.2, pasaron las 23 pruebas de R1.4 y las 25 de R1.4-R2. Se verificaron también las descargas de Fashion-MNIST, MNIST y 20 Newsgroups y la preparación de las señales de UCI HAR. [Pruebas de R1.4](../implementacion/phase5_GALAXY/galaxy_2/revisions/r1_4/tests/test_revision.py) · [Pruebas de R1.4-R2](../implementacion/phase5_GALAXY/galaxy_2/revisions/r1_4_r2/tests/test_revision.py)

Los contrastes de poda, reactivación, herencia y aprendizaje continuo tienen protocolos y unidades estadísticas propios. En cada carpeta se indica si el comando recalcula medias desde mediciones individuales o lee una comparación ya consolidada.

## Figuras y examen de los modelos visuales

Con el entorno de análisis, `python experimentos/figuras/generar.py` reconstruye la galería completa en `salidas/galeria/`. Para la comparación de CIFAR-100, el generador verifica que los cuatro protocolos identifican el mismo examen oficial. Comprueba la cuadrícula temporal y el área de validación de las 25 vidas densas. Para las 100 clases, compara contra los hashes originales de las predicciones, verifica que las etiquetas coinciden entre modelos y reconstruye los aciertos de cada semilla a una y dos vistas.

Los valores de la galería resumen las ejecuciones históricas. Como comprobación adicional, se repitió la inferencia del híbrido con los pesos seleccionados por validación y las 10.000 imágenes oficiales. El checkpoint 601033 obtuvo 69,26 % a una vista y 70,78 % con imagen y espejo en la RTX 5090. [Galería y tablas](../resultados/galeria/README.md) · [Cómo repetir el examen](../experimentos/diccionario_visual/README.md)
