# Poda por daño estimado

¿Cuánto se puede retirar de una red ya entrenada conservando su acierto? Se congelan los pesos, se elige una dosis en validación y se evalúa la red compactada. La clasificación por daño usa el efecto estimado de retirar una unidad. El control aleatorio retira la misma cantidad de unidades.

| Experimento | Antes | Después | Lectura |
|---|---:|---:|---|
| Fashion-MNIST, tres redes densas, examen de 9.000 imágenes | 88,67 %, 535.818 parámetros | 88,73 %, 377.290 parámetros | Retirar el 25 % de las neuronas en cada capa liberó el 29,59 % de los parámetros. La diferencia media fue +0,06 pp (IC 95 % de −0,14 a +0,26). |
| CIFAR-100, CNN con ramas, cinco semillas, evaluación interna de 5.000 imágenes | 40,48 % | 38,81 % con la primera dosis positiva | La primera dosis (3,125 % nominal de canales) superó la pérdida tolerada en validación para varias semillas. La dosis elegida fue 0 %. |

El examen de Fashion-MNIST compara prendas de diez clases. CIFAR-100 distingue cien categorías y aquí utiliza la partición interna del experimento convolucional con clases mezcladas. La facilidad para compactar depende de la arquitectura y de la tarea. Los resultados de esta tabla se refieren a redes ya entrenadas.

```bash
python3 experimentos/comparar.py poda
```

El comando recalcula las medias de Fashion-MNIST a partir de las filas de cada red e imprime la curva consolidada original de CIFAR-100. [54 mediciones de Fashion-MNIST](examen_fashion.json) · [Dosis y controles de la CNN](examen_cnn_cifar100.json) · [Código de la intervención](../../implementacion/phase8/phase8_5_r3/redes.py)

[Ver la figura de este experimento](../../resultados/galeria/poda.png)

La intervención en el duelo de balizas mide el cambio en la habilidad más afectada de cada mundo al retirar patrones de dos cabezas de decisión. El archivo incluye las cinco dosis con los mundos congelados y las variantes durante la vida. [Resultados por dosis y régimen](arena_balizas.json)

Antes del estudio de poda, la CNN con ramas y el controlador anterior había logrado 40,47 % en CIFAR-100 frente a 39,51 % de la CNN convencional. Se usaron clases mezcladas, experiencia previa en prendas y 1.280 actualizaciones en destino. Los tamaños diferían. [Comparación visual previa, con controles e intervalos](comparacion_visual_previa.json)

## Recordar la regla A tras practicar otras dos

En este juego se ve la orientación de dos balizas, la actual y la anterior. Según la regla, una de ellas indica cuál de cuatro respuestas es correcta. En 64 mundos de 16 genealogías, cuatro jugadores compartieron genoma, señales y oportunidades de práctica. Al volver a la regla A tras 720 partidas en B y C, se midió su probabilidad de acertar **antes de practicar A otra vez**. Elegir una respuesta uniformemente al azar da un 25 %.

| Política de poda | A antes de la ausencia | A al regresar |
|---|---:|---:|
| Patrones elegidos por daño estimado | 86,46 % | 68,15 % |
| Conservar todo | 86,46 % | 68,25 % |
| Eliminar ramas completas por desuso | 86,46 % | 34,46 % |
| Patrones aleatorios en las mismas ramas y a igual dosis | 86,46 % | 56,05 % |

La poda guiada superó a la de ramas completas por 33,69 puntos porcentuales (IC simultáneo del 95 % de 20,61 a 46,76). La diferencia frente a conservar todo fue de −0,10 puntos (−0,52 a 0,32). El registro conserva las mediciones por mundo, método y duración de la ausencia. [Mediciones de retorno](retorno_balizas.json) · [Diseño y unidad de análisis](../../implementacion/phase8/phase8_5_r2/PROTOCOLO.md)
