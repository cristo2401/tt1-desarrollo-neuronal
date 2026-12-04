# Organismo actual de arena

Esta carpeta contiene una vida del aprendiz de arena con la regla de poda por daño. Se eligió el primer mundo por identificador, `l00-s0-v0`, y el intervalo largo de 720 partidas fuera de la tarea inicial. El checkpoint corresponde al final de la partida 912. Esta elección permite inspeccionar un caso reproducible, incluso cuando alguna habilidad se conserva mal.

En cada partida el organismo recibe una señal de contexto y observaciones de balizas. Su política asigna probabilidades a cuatro movimientos. En algunas reglas importa la baliza presente y en otras importa la anterior. Los pesos se actualizan con las acciones y recompensas. Cada 16 partidas se revisan el crecimiento y la poda. En esta implementación crece abriendo una rama residual cuando se cumplen las condiciones de desarrollo. Para podar evalúa contribuciones dentro de las ramas, puede atenuarlas y mantiene la información necesaria para revisar la intervención. [Implementación del aprendiz](../implementacion/phase8/phase8_5_r1/aprendiz_arena.py) · [Reglas del juego](../implementacion/phase8/phase8_5/relevo85.py)

## Cargar, verificar y seguir practicando

Desde la raíz, con el entorno Mamba de modelos instalado, ejecuta lo siguiente.

```bash
mamba run -n tt1-modelos python organismo_actual/demostrar.py
mamba run -n tt1-modelos python organismo_actual/demostrar.py --verificar-trayectoria
mamba run -n tt1-modelos python organismo_actual/demostrar.py --tarea C --observacion 3 --practicar 8 --semilla 2026
```

| Regla de la arena | Acierto esperado en la partida 912 |
|---|---:|
| A | 98,90 % |
| B | 92,05 % |
| C | 6,97 % |

El examen enumera las 16 combinaciones de baliza actual y anterior con tres variantes de la señal por regla. El acierto es la probabilidad media que la política asigna al movimiento correcto. En el estado terminal hay dos ramas residentes. En el ejemplo de ocho partidas nuevas en C, su acierto sube a 36,79 % y el de B baja a 62,74 %. La práctica adicional transcurre en memoria. Cada invocación vuelve a cargar el punto de partida publicado.

## Qué contienen los archivos

- [pesos_y_estado.json](pesos_y_estado.json) conserva los pesos compartidos y locales, la asignación de ramas y rutas, el genoma expresado, los recuerdos de poda, los contadores y los estados aleatorios internos. Incluye las huellas históricas del estado y de la trayectoria.
- [Testigo en la partida 256](../implementacion/phase8/phase8_5_r2/artifacts/testigos/l00-s0-v0.json) conserva el organismo y el estado de los dos flujos del juego. La verificación continúa las 656 partidas restantes, contrasta 164 exámenes, las cinco intervenciones estructurales, todas las acciones y recompensas, y el estado terminal completo.
- [Registro del mundo](../implementacion/phase8/phase8_5_r2/artifacts/mundos/l00-s0-v0.json.gz) contiene las evaluaciones históricas de este mundo. La restauración contrasta el checkpoint distribuido con el SHA-256 terminal del registro.

La verificación portátil exige igualdad de observaciones discretas y permite una diferencia absoluta de hasta `1e-9` en magnitudes de punto flotante. Informa además si el estado reconstruido produjo idéntica huella binaria. La opción `--exacta` exige igualdad bit a bit con el entorno científico original. [Versiones y condiciones de reproducción](../documentacion/reproducibilidad.md)

[Ver el historial de las tres reglas durante las 912 partidas](../resultados/galeria/vida_en_la_arena.png) · [Calendario de práctica](calendario.csv)
