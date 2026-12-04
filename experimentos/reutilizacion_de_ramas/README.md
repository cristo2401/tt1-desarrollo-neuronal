# ¿Qué se recuerda al reactivar una rama?

El organismo aprende tres reglas de la arena de flechas (seguir la flecha, invertirla o girar un cuarto de vuelta), con dos ramas residentes y un archivo. Al regresar una regla se mide el acierto de la política inmediatamente después de procesar la señal de contexto y antes de practicar. Se compara el selector con acceso a la reactivación frente al mismo selector con esa acción deshabilitada. Ambos aprendieron y tuvieron acceso a sus ramas residentes.

| Panel | Con reactivación | Sin reactivación | Diferencia emparejada |
|---|---:|---:|---:|
| Principal | 91,37 % | 45,57 % | +45,80 pp |
| Réplica con ligas nuevas | 90,63 % | 45,26 % | +45,38 pp |

Cada panel tiene 128 ligas independientes y 512 regresos por condición. Las dos políticas reciben la misma secuencia en cada comparación. Una reactivación puede desplazar otra habilidad al ocupar su plaza. El examen al llegar mide recuerdo inmediato y tiene un significado diferente de la media final de las tres reglas.

```bash
python3 experimentos/comparar.py ramas
```

[Retornos por liga, jugador, bloque y condición](retornos.csv) · [Análisis original con intervalos y costes de reactivación](paneles.json) · [Implementación de las métricas](../../implementacion/phase7/phase7_2_r4/metrics_r4.py)

[Ver la figura de este experimento](../../resultados/galeria/reactivacion.png)
