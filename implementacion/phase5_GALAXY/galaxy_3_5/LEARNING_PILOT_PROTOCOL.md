# Diagnóstico supervisado del piloto — 15 de octubre de 2026

Este registro precede al primer ajuste de evaluadores. El atlas piloto ya fue analizado:
no se transforma en evidencia confirmatoria ni en reserva.

Se conserva el horizonte principal previsto de 256 updates. Los horizontes 64 y 512
quedan como diagnóstico temporal, no se elige el mejor para cada candidato.
Doce configuraciones: aditivo, ridge, árbol, MLP, paso de mensajes, atención con
0/1/3 reciclajes, control de profundidad sin atención y tres ablaciones
(contexto, probes y relaciones). El control de profundidad se compara por coste
medido: no se presume equivalencia exacta de FLOP. Embedding 32 y menos de
100.000 parámetros por miembro. Ningún predictor modifica el receptor.

Tres folds por índice de bloque módulo tres, preservando juntos cinco linajes.
Entrenamiento exclusivamente con réplica de datos 0 de los otros bloques;
evaluación exclusivamente con réplica de datos 1 del bloque retenido. Así se
prueba simultáneamente novedad de piezas y stream, condicional a seis mecanismos
procedurales conocidos. Los dos sitios y dos inicializaciones no son réplicas
independientes. Hay sólo doce bloques y dos streams: precisión limitada.

Tres semillas por configuración/fold, ensemble explícito de tres miembros para
la evaluación operativa: hasta 108 ajustes, no 36 modelos de coste unitario.
Ridge determinista repetida no añade evidencia. Cada miembro neural realiza
120 épocas de batch completo, AdamW lr 0,002, weight decay 0,01, clip 3;
sin parada o elección de época por los resultados de validación.
Normalización sólo en ajuste, Huber en puntos porcentuales para efecto individual
B, interacción B y marginal A; pérdida adicional para el marginal B compuesto.
Ridge alpha 10; ExtraTrees 64 árboles, profundidad 5, hoja mínima 8.
El aditivo aprende sólo el efecto individual y fija interacción cero.

Se guardan predicciones/rankings antes de evaluarlos mediante el selector común:
dos Q y el control P, desempates a favor de P y después orden registrado.
Se informa frente a uniforme exacta, tamaño, P y NOOP; primera recomendación sin
pruebas, MAE, interacción, retención y sensibilidad por bloque. Fallos consumen
presupuesto. Sin filtrado por daño A. Las cabezas de memoria/reparación e intervalos
calibrados quedan no disponibles, no rellenadas con cero.

Las comparaciones son de desarrollo. No se declara ganador estadístico, no se
habilita despliegue, no se abre reserva y no se decide el presupuesto principal
automáticamente. Hashes de código, protocolo, atlas y splits se congelan al comenzar.
