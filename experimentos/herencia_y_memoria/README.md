# Herencia de reglas y aprendizaje continuo

**Herencia.** Dos hijos del mismo progenitor nacen con pesos nuevos. Uno recibe una copia de las reglas de desarrollo y otro recibe dos mutaciones. Juegan las mismas 384 partidas. Entre 64 descendientes por condición de ascendencia G3, la copia acumuló 180 crecimientos y 109 podas, y los mutantes 169 y 96. La ventaja media de los mutantes en el área de aprendizaje fue +0,77 puntos sobre 100 (16 corridas, IC simultáneo del 95 % de −0,40 a +1,95). Las reglas heredadas permiten que los hijos desarrollen estructuras propias. La ventaja de introducir mutaciones al azar quedó incierta. [Datos por ascendencia y contraste](descendientes.json) · [Diseño de la comparación](../../implementacion/phase8/phase8_5/PROTOCOLO.md)

**Aprendizaje continuo.** En otro experimento se recorren ocho tareas, se evalúa lo conservado con los pesos congelados y se mide el reaprendizaje. La red dinámica y el control de capacidad fija reciben el mismo presupuesto. Con el contexto inferido, la dinámica conservó 57,26 % frente a 56,02 % en el panel principal y 56,15 % frente a 55,80 % en la réplica. Los dos intervalos emparejados de la diferencia incluyeron cero. [Resultados por tarea, condición y panel](aprendizaje_continuo.json)

```bash
python3 experimentos/comparar.py herencia
```

El comando calcula la media de los 16 contrastes de herencia y consulta las mediciones consolidadas de retención de ambos paneles.

[Ver la figura de este experimento](../../resultados/galeria/herencia.png) · [Ver el regreso a las ocho tareas](../../resultados/galeria/aprendizaje_continuo.png)

En el ensayo de regeneración se contrastó la restauración de una memoria pequeña con la exposición a un mentor. Se registraron los contrastes factoriales por panel, el número de lesiones verificadas y los controles. [Mediciones de regeneración y mentoría](mentoria_y_regeneracion.json)

El piloto anterior de reglas de desarrollo expuso a un mismo organismo a las tareas A y B. Se compararon objetivos de adquisición y de conservación. [Efecto de cambiar el objetivo del controlador](piloto_objetivos_adn.json)

Para las pruebas históricas de SOL.1, descarga los ocho donantes con `python3 experimentos/herencia_y_memoria/descargar_pesos_sol.py` desde la raíz. El descargador valida cada archivo con el manifiesto original y reutiliza copias verificadas. [Manifiesto y componentes heredables](../../implementacion/phase5_sol_1/configs/upstream_manifest.json) · [Pesos descargables](https://github.com/cristo2401/tt1-desarrollo-neuronal/releases/tag/pesos-sol-5.89-v1)
