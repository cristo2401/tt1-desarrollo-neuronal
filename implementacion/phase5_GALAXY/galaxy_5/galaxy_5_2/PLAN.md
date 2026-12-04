# GALAXY.5.2 Memoria episódica causal

Esta fase comprueba si los programas construidos con primitivas pueden guardar información útil de una llamada a otra, si una selección basada en entrenamiento la encuentra y si una poda protegida la conserva después de aprender otra tarea. No cierra Phase 5 completa ni adelanta la memoria estructural, regeneración aprendida o enseñanza de Phase 6.

## Preguntas y recorrido

1. **Capacidad disponible.** Generar programas con la física G1/M1 existente, sin añadir una arquitectura humana de memoria al buscador. Medir el menú completo para distinguir falta de piezas de mala selección.
2. **Necesidad del pasado.** Construir pares con consulta idéntica y etiqueta opuesta según una señal anterior. Sin estado, cualquier predictor determinista obtiene exactamente 50% en estos pares. Separar una señal global SET de una señal espacial GRID cuya media global se cancela.
3. **Aprendizaje y selección.** Comparar selección por precisión interna corta y larga, tamaño, elección aleatoria y NOOP. Entrenar una copia con estado eliminado y un currículo de demoras fijado antes del experimento. No entrenar otro controlador neuronal sin comprobar primero estas oportunidades.
4. **Conservación.** Aprender A, insertar neutralmente una rama para B y aprender C con aislamiento. Comparar la decisión de poda que protege todas las tareas con la que sólo mira C. La conservación sigue siendo una regla explícita, no una capacidad emergente del genoma.
5. **Intervención y recuperación.** Reset, permutación entre episodios, intercambio entre gemelos opuestos y control de identidad. Retirar físicamente la rama, exigir daño verificable, comprobar reactivación exacta y comparar reparación con una rama recién inicializada frente a aprendizaje nuevo desde A.
6. **Alcance.** Volver a entrenar las piezas seleccionadas en las tareas episódicas originales. Medir demoras más largas y un GRU convencional como control positivo separado del buscador.

## Decisiones previas

Se implementará todo en esta carpeta y se conservarán los sellos de 5.1 y anteriores. La elección del dispositivo se basará en un benchmark, no sólo en VRAM disponible. Se usará el entorno Mamba existente, procesos CPU independientes si resultan más rápidos y checkpoints atómicos reanudables. vLLM permanecerá apagado.

El protocolo fija 32 contextos nuevos, criterios y presupuesto. El examen externo sucede después del sello de decisiones. El currículo y los controles son análisis secundarios previstos: no sustituyen una prueba principal negativa. No se abrirá automáticamente GALAXY.5.3.

El bloque de presupuestos que obligan a reutilizar y de adaptación compartida descrito en 5.1 queda para un experimento posterior. Aquí se ejecuta su componente de memoria causal, como pidió el usuario. No se aplica el predictor 5.1 fuera de su distribución de tareas y características ni se afirma superarlo.

## Fundamento metodológico

Resolver un retardo no garantiza extrapolar a otros: se medirán por separado. Esta precaución coincide con la evidencia de [Haviv, Rivkind y Barak, ICML 2019](https://proceedings.mlr.press/v97/haviv19a.html). El currículo con varios retardos es una hipótesis específica de GALAXY, motivada por el papel del objetivo de entrenamiento en las dinámicas recurrentes estudiado por [Khajehabdollahi y colaboradores, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/54e45765d0f0b797027948bfe8be6446-Abstract-Conference.html); no se presume reproducir sus resultados.
