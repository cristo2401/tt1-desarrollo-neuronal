# Protocolo A — Implantación, fijado antes de observar resultados

Namespace `GALAXY46R1_IMPLANT_20261023_V1`. Diagnóstico, no confirmación de
superioridad general ni reutilización del conjunto de evaluación de 4.6.

## Diseño

- Dos familias: SET_EPISODIC y GRID_MULTISCALE; ocho bloques independientes por
  familia (semillas de datos, receptor, P y Q distintas).
- Receptor Carrier heredado: host de 1796 parámetros + P aleatorio G0 de 768.
  Dos puntos de partida con idéntica inicialización: INITIAL y PRETRAINED_A.
  A: 2048 ejemplos, 256 actualizaciones, calificación independiente 1024,
  mínimo 85%. No reemplazar bloques fallidos; cobertura mínima 7/8 por familia.
- B: 512 o 4096 ejemplos; inner 1024 y outer nuevo 1024. Estos tamaños son
  tratamientos: no se afirma que el pequeño sea subconjunto del grande.
- Cinco brazos por punto de partida y tamaño: NOOP, HUMAN_PRE, HUMAN_POST,
  STATIC_PRE, STATIC_POST. Q humano y Q estático tienen 768 parámetros; el
  conteo completo, estado y costes se registran por separado.
- Q humano: testigo sellado de 4.6, nunca disponible al buscador. Memoria:
  LINEAR(8 con TANH interno), ADD_STATE, WRITE_STATE. Espacio: SHIFT(-1),
  LINEAR(8 con TANH interno), ADD_INPUT. Es un control de existencia, no un
  techo de rendimiento ni un generador entrenado.
- Gates inicialmente cero, neutralidad exacta de dos llamadas verificada.
  Plasticidad ALL en todos los brazos. Inicialización de Q constante entre
  sitios y puntos de partida dentro de cada bloque/tipo de Q.
- Ajuste heredado: AdamW, lr .0007, weight decay .00008, batch 32, clip 3.
  1024 actualizaciones por brazo; mediciones a 256 y 1024 en una misma
  trayectoria. Mismo stream de minibatches/RNG entre brazos del mismo bloque
  y tamaño. Los puntos 256 no son entrenamientos independientes.
- 320 ajustes de B + 16 preentrenamientos A = 331776 actualizaciones máximas.
  No confundir pasos igualados con MAC o tiempo igualados.

## Decisiones fijadas

Se usan **sólo inner, PRETRAINED_A, 4096 ejemplos, 1024 pasos**, ocho bloques
como unidades independientes. Evaluación outer sólo descriptiva posterior.

Memoria elegible si HUMAN−NOOP >=2 puntos porcentuales en promedio, al menos
6/8 diferencias positivas y el reset de **Q** reduce la precisión de la segunda
llamada >=2 puntos en promedio, con al menos 6/8 efectos positivos. Esto exige
memoria útil, no sólo logits diferentes. Reportar además permutación y reset
de todo el estado, precisión de primera/segunda llamada y A.

Espacio elegible si HUMAN−NOOP >=3 puntos en promedio, al menos 6/8 positivos
y precisión HUMAN >=55%. No se exige superar el estático para elegibilidad;
esa comparación se reporta íntegra y puede limitar cualquier conclusión.

Preferir PRE si pasa; si no, POST si pasa. Si ninguno pasa, detener la búsqueda
en esa familia y localizar la limitación con INITIAL, datos, horizonte, gates y
gradientes. No bajar umbrales después de observar resultados. La elegibilidad
es una puerta de ingeniería diagnóstica, no un test estadístico confirmatorio.

Exportar a la búsqueda sólo familia, elegibilidad, sitio y presupuesto; no
programas, pesos, predicciones, exactitudes ni ejemplos de los controles humanos.
Resultados individuales y contrastes completos permanecen en auditor_artifacts.
Intervalos descriptivos: bootstrap pareado por bloque, 10000 remuestreos, semilla
fija, 95%; sin inflar N con ejemplos, horizontes o permutaciones.

## Reproducibilidad y paradas

Sello SHA256 de fuentes, pruebas, protocolo y dependencias antes de ejecutar A;
verificarlo al reanudar. Resultados inmutables; checkpoints recuperables cada 16
pasos. Registrar fallos sin sustituir semillas. No probar reservados históricos,
no reiniciar modelos de servicio, no declarar que los sintéticos prueban texto,
visión natural o RL. El entrenamiento del selector está condicionado a B.
