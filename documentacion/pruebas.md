# Pruebas de la entrega pública

El 4 de diciembre de 2026 se probó la entrega desde un clon HTTPS sin credenciales, en Linux x86-64 y con entornos Mamba recién creados. La campaña de crecimiento se entrenó desde los datos oficiales. Para los dos clasificadores visuales se cargaron los pesos publicados y se repitió la inferencia sobre las 10.000 imágenes de examen.

| Qué se probó | Resultado observado |
|---|---|
| Crecimiento en CIFAR-100 | Coincidieron las tres métricas en las 25 parejas semilla–condición, la identidad del examen y las cinco trayectorias. La red que crece alcanzó 23,72 % de acierto balanceado medio y la fija de igual tamaño final, 21,45 %. |
| Checkpoint y reanudación | Los cinco tensores del estado de la semilla 4101 coincidieron valor por valor con el checkpoint publicado. Volver a ejecutar el modo completo reutilizó los 25 entrenamientos terminados. |
| Clasificadores en la RTX 5090 | El diccionario de bloques acertó 4.670 imágenes a una vista y 4.916 con espejo. El híbrido acertó 6.926 y 7.078. Cada pareja corresponde al checkpoint publicado de ese modelo. |
| Organismo de arena | Se reconstruyeron 656 partidas, 164 exámenes y cinco intervenciones. El entorno de referencia reprodujo bit a bit el estado terminal. También se restauró el organismo y se prosiguió ocho partidas en C. |
| Entrega académica | Se regeneraron las dos tablas de crecimiento y las nueve figuras de la galería. Al recompilar el informe de 10 páginas con las dependencias fijadas, el PDF tuvo el mismo SHA-256 que el publicado. |
| Módulos científicos seleccionados | Se ejecutaron 40 suites en CPU y las dos pruebas específicas de CUDA en la GPU. La selección cubre datos, plasticidad, herencia, primitivas, aislamiento del buscador, checkpoints y continuidad de la arena. [Detalle por suite](../resultados/verificacion_modulos.json) |

El informe ampliado tiene 15 páginas. Se contrastaron las ecuaciones con las implementaciones y los registros públicos, incluida la tabla de restauración y mentoría. Dos compilaciones de sus fuentes LaTeX con Tectonic 0.17.0 produjeron el mismo PDF. [Informe y fuentes](../informe/README.md)

## Comprobar los resultados principales

Los comandos parten de la raíz del clon, con los entornos instalados según el README. El primero verifica los archivos distribuidos. El segundo recalcula la tabla en CPU y compara las dos campañas publicadas.

```bash
sha256sum -c documentacion/SHA256SUMS
mamba run -n tt1-analisis python experimentos/crecimiento_cifar100/reproducir.py --verificar-replica
```

Para entrenar y comparar tu propia campaña completa en una GPU NVIDIA compatible, ejecuta las dos órdenes siguientes. La segunda comprueba las 75 mediciones, los eventos de crecimiento y el identificador del examen. Las tablas de tu campaña quedan en `salidas/crecimiento_cifar100/cuda/`.

```bash
mamba run -n tt1-cuda python experimentos/crecimiento_cifar100/entrenar.py completo --dispositivo cuda
mamba run -n tt1-analisis python experimentos/crecimiento_cifar100/reproducir.py --verificar-entrenamiento salidas/crecimiento_cifar100/cuda
```

## Pruebas de los módulos

Para una primera prueba en Linux x86-64 puedes reconstruir la vida de arena con datos incluidos en el clon. El entorno fija NumPy y OpenBLAS porque las últimas cifras de los pesos intervienen en la huella binaria. En el entorno de CPU de uso general, la verificación portátil evalúa las mismas decisiones y admite diferencias de hasta `1e-9` en flotantes.

```bash
mamba env create -f entorno/pruebas-linux-64.yml
mamba run -n tt1-pruebas python organismo_actual/demostrar.py --verificar-trayectoria --exacta
mamba run -n tt1-pruebas python documentacion/probar_modulos.py phase8_0 phase8_5_r1_arena
```

Para ejecutar las 40 suites, prepara primero Fashion-MNIST, MNIST, KMNIST, Kuzushiji-49, CIFAR-10 y CIFAR-100. Prepara también los cuatro escenarios `text20`, `har`, `k49lt` y `cifar100` según la guía de datos. El ensayo de aislamiento requiere `bwrap` (Bubblewrap) en Linux con permisos para crear un espacio de nombres. SOL.1 usa ocho checkpoints históricos opcionales, de unos 77 MiB en total. El descargador verifica cada uno mediante el SHA-256 fijado en el protocolo. [Descarga y preparación de datos](reproducibilidad.md#datos-y-salidas) · [Pesos de los ocho donantes](https://github.com/cristo2401/tt1-desarrollo-neuronal/releases/tag/pesos-sol-5.89-v1)

```bash
mamba run -n tt1-pruebas python experimentos/herencia_y_memoria/descargar_pesos_sol.py
mamba run -n tt1-pruebas python documentacion/probar_modulos.py
```

Cada suite se ejecuta en su propio intérprete y deja un registro y un XML en `salidas/pruebas/`. Se pueden consultar los nombres con `--listar` y ejecutar sólo los que interesen. Las dos pruebas que CPU omite ejercitan el backend CUDA y la reanudación exacta de un optimizador en GPU.

```bash
mamba install --freeze-installed -n tt1-cuda -c conda-forge 'pytest>=9,<10'
mamba run -n tt1-cuda python documentacion/probar_modulos.py --cuda
```

## Alcance de la comprobación

Las métricas de poda, reactivación y herencia se recalcularon o consultaron según el nivel de detalle de los registros publicados. El reentrenamiento de extremo a extremo de esta auditoría corresponde a la campaña densa de CIFAR-100. Las campañas históricas de búsqueda y selección de arquitecturas tienen sus propios protocolos y presupuestos.

La copia portátil del controlador de GALAXY.5.3 conserva los pesos y la calibración de la jerarquía entrenada. Al compararla con el cargador del laboratorio en 48 decisiones de desarrollo, coincidieron las acciones, los vetos y las 384 estimaciones de riesgo. Cada prueba de SOL.1 vincula, cuando corresponde, los metadatos históricos con tensores reconstruidos desde el corpus mediante su SHA-256. [Procedencia del controlador](../implementacion/phase5_GALAXY/galaxy_5/galaxy_5_3/artifacts/controlador_5_3.procedencia.json) · [Protocolo del examen visual](../experimentos/diccionario_visual/README.md) · [Recompilar el informe](../informe/README.md)
