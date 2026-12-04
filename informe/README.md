# Informe final de INF396

[Leer el informe final en PDF](informe_final_inf396.pdf) · [Documento principal en LaTeX](final/main.tex) · [Bibliografía BibTeX](final/referencias.bib) · [Figuras y generador](final/figuras/)

El informe de Cristóbal Matías Cesped González, Ingeniería Civil Informática, estudia el crecimiento, la poda, la reactivación de ramas, el diccionario de bloques, la herencia y el aprendizaje continuo. Las figuras y las tablas se apoyan en resultados emparejados. Al final de cada estudio hay enlaces al registro o protocolo que respalda la comparación.

La edición ampliada incluye 21 ecuaciones numeradas. Las secciones 2 a 5 explican el ajuste de pesos, el disparador de crecimiento y la poda por daño. Las secciones 6 a 8 explican cómo se puntúan los bloques, cómo se elige una rama y cómo se miden la herencia y el recuerdo. Las ecuaciones se acompañan de ejemplos calculados con los resultados del proyecto y de enlaces a la implementación.

## Compilar el PDF

Desde la raíz del clon, con GNU Make y Tectonic instalado, ejecuta:

```bash
make -C informe final
```

El resultado se escribe en `informe/informe_final_inf396.pdf`. La primera compilación con Tectonic necesita internet para obtener los paquetes de LaTeX que falten. También se admite `latexmk` con XeLaTeX, los paquetes de español y BibTeX. Las figuras vectoriales ya están en Git. Compilar requiere solo LaTeX y GNU Make. [Instalación de Tectonic](https://tectonic-typesetting.github.io/en-US/install.html)

Con Mamba puedes instalar el compilador de forma aislada:

```bash
mamba create -n tt1-informe -c conda-forge tectonic make poppler
mamba run -n tt1-informe make -C informe verificar-final
```

La verificación comprueba el PDF, las citas y las referencias. Para editar directamente en Overleaf, sube el contenido de [final/](final/) y elige `main.tex` y XeLaTeX como compilador.

## Regenerar las figuras desde los registros

Con el entorno de análisis definido en el repositorio:

```bash
mamba env create -f entorno/analisis.yml
mamba run -n tt1-analisis python informe/final/figuras/generar.py
make -C informe final
```

En Linux x86-64 también se puede recuperar exactamente el entorno empleado en las figuras publicadas. Incluye Python 3.12.16, Matplotlib 3.11.2 y las bibliotecas de fuentes y compresión. El PDF final se compiló con Tectonic 0.17.0.

```bash
mamba create -n tt1-figuras-final -f informe/entorno-figuras-linux-64.txt
mamba run -n tt1-figuras-final python informe/final/figuras/generar.py
make -C informe verificar-final
```

El generador usa las trayectorias de validación y el examen de CIFAR-100, las ablaciones de Fashion-MNIST y del duelo de balizas y los dos paneles de ocho tareas. La figura de arquitectura se dibuja dentro del documento con TikZ. Se pueden [ver los nueve gráficos adicionales](../resultados/galeria/README.md) o [reentrenar las cinco semillas de CIFAR-100](../experimentos/crecimiento_cifar100/README.md).

## Entrega parcial

El documento del 24 de octubre conserva sus fuentes en esta carpeta y sus resultados en el estado de esa fecha. `make -C informe check` verifica la entrega parcial y `make -C informe zip` empaqueta sus fuentes. [PDF parcial](entrega_parcial_inf396.pdf) · [Fuente del parcial](main.tex)
