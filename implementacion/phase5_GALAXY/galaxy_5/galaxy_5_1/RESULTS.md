# GALAXY.5.1 Resultados del control aprendido de plasticidad

GALAXY.5.1 está implementada y evaluada. El controlador aprendido mejora frente a selección corta y replay fijo, pero la superioridad frente al aislamiento más fuerte queda en el límite estadístico y no satisface el criterio primario estricto. La fase aporta un predictor de resultados largos útil y un atlas contrafactual nuevo; no demuestra aún regulación diversa de plasticidad ni memoria causal robusta.

La fuente de conclusión es [audited_summary.json](auditor_artifacts/audited_summary.json). El [plan](PLAN.md), el [protocolo previo](PROTOCOL.md), las dos correcciones técnicas y los análisis posteriores se conservan separados. GALAXY.5.0 y las fases anteriores permanecen intactas.

## Qué se ejecutó

Se completaron 32 contextos de aprendizaje, 16 de calibración y 32 de evaluación, equilibrados entre SET y GRID y entre los dos órdenes de tareas. Las 80 anclas superaron la cualificación. Hay 160 bancos de 512 entradas: 81.920 entradas y 70.596 programas físicos únicos. Los grupos estructurales candidatos son disjuntos entre particiones, aunque las primitivas y las anclas P siguen siendo compartidas conceptualmente.

Cada decisión compara cuatro programas y NOOP bajo cuatro regímenes: aislamiento, adaptación del cuerpo con módulos antiguos congelados, replay 25% y replay 50%. Los ensayos cortos tienen 128 actualizaciones y los largos 1024, con inicialización y receptor comunes. TRAIN/CAL contienen las 20 alternativas largas, incluidas las no elegidas, para un total de 1.920 pares de ensayo corto/largo (20 por etapa, dos etapas y 48 contextos). Son observaciones correlacionadas dentro de 48 contextos, no 1.920 réplicas independientes.

El controlador recibe 114 features y predice correcciones corto→largo. La calibración eligió un ensemble de 3 MLP residuales, con penalización de incertidumbre 0,5. También se evaluó ridge y selección por resultados cortos. No se entrenó un generador ni RL.

La evaluación incluye 192 trayectorias persistentes A→B→C, seis políticas, inferencia externa congelada y recuperación frente a modelos nuevos de igual anatomía. Un diagnóstico adicional entrenó 160 alternativas largas en 8 receptores externos después de sellar las decisiones. Ninguno de esos resultados volvió al selector.

## Comparación externa

Medias porcentuales sobre 32 contextos. Retención se refiere a precisión de A/B al terminar C, no al uso de estado dentro de un episodio.

| Política | Precisión final A/B/C | Retención A/B | Olvido A/B en pp | Parámetros finales medios del organismo |
|---|---:|---:|---:|---:|
| Aislamiento con selección corta |76,52|80,86|0,00|3.266|
| Replay 25% fijo |73,46|75,32|6,20|3.266|
| Selector corto conjunto |74,85|78,01|3,10|3.314|
| Regresión ridge |77,34|81,12|0,17|3.795|
| Controlador neuronal |77,33|81,01|0,00|3.458|
| Red estática grande con replay |70,84|73,68|5,95|9.103|

El contraste primario neuronal−aislamiento es **+0,81 pp**, IC 95% **[0,00; 1,97]**. La retención cumple no inferioridad: **+0,16 pp**, IC 95% **[−0,30; 0,77]**, frente a un margen de −2 pp. La cobertura es 100%. Sin embargo, el requisito de un límite inferior estrictamente mayor que cero no se cumple: **el gate primario no pasa**.

El auditor original produjo un límite de 3,6×10⁻¹⁶ pp y marcó el gate como positivo por redondeo de coma flotante. La revisión con conteos enteros de aciertos, el mismo seed y las 10.000 réplicas fijadas da exactamente cero. Se preserva el resultado bruto y se corrige la interpretación en el resumen auditado. Una sensibilidad posterior con 100.000 réplicas da [0,003; 1,981] pp: confirma que la decisión está en el borde, no justifica reemplazar el análisis fijado ni proclamar superioridad robusta.

Contrastes secundarios, sin corrección por multiplicidad:

| Controlador neuronal frente a | Diferencia final en pp | IC 95% |
|---|---:|---:|
| Selector corto conjunto |+2,48|[1,66; 3,55]|
| Replay 25% fijo |+3,87|[3,43; 4,32]|
| Red estática grande |+6,49|[5,96; 7,01]|
| Regresión ridge |−0,01|[−0,28; 0,28]|

Hay evidencia secundaria favorable frente a decisiones cortoplacistas. No hay evidencia de que la red neuronal supere a la regresión. La comparación estática iguala actualizaciones de búsqueda más commit, no FLOPs: no demuestra superioridad universal frente a arquitecturas estáticas bien ajustadas. Su horizonte intermedio 1024 está en el análisis descriptivo; el horizonte C 1024 parte de B entrenado 3584, no constituye otra trayectoria completamente 1024.

![Adquisición y conservación](auditor_artifacts/overview.png)

## Qué aprendió el controlador

Eligió ISOLATE en 64/64 decisiones. Por tanto, la conservación exacta observada se obtiene usando un mecanismo de congelación explícito; no demuestra que las primitivas hayan descubierto solas cómo evitar el olvido. El controlador sí eligió más crecimientos: 39 adiciones frente a 10 del aislamiento con selección corta. La poda determinista retiró 26 de esas 39 ramas, dejando 13 ramas nuevas distribuidas entre 32 organismos. Eso no prueba por sí solo que las ramas retiradas hayan actuado como docentes: haría falta una ablación específica de su contribución durante el aprendizaje.

En el diagnóstico externo de 8 receptores B, la mejor acción del menú largo también fue ISOLATE en 8/8. Elegir siempre congelar es compatible con la estructura de esta prueba, no evidencia suficiente de que el selector sea incapaz de escoger otra cosa. La distancia media al mejor valor del menú fue 0,72 pp para el controlador, 0,82 para ridge, 2,06 para aislamiento corto y 2,75 para SHORT. Es un techo finito de 20 acciones antes de poda, no un óptimo global ni una evaluación completa de receptores C.

En CAL, el error de predicción de precisión actual bajó de 13,99 pp usando el ensayo corto a 5,86 pp con el predictor. Pero el error de retención media aumentó de 3,38 a 4,64 pp. El error TRAIN cercano a 0,66 pp y el error CAL de 5,86 pp muestran una brecha importante; no debe confundirse ajuste de entrenamiento con generalización perfecta.

## Qué no está resuelto

El promedio final neuronal fue 83,03% en SET y 71,64% en GRID, incluyendo el ancla A fácil. Por mecanismo, SET_COMPOSITION alcanzó 84,18%, SET_EPISODIC 71,34%, GRID_EPISODIC 69,58% y GRID_MULTISCALE sólo 52,34%.

En la segunda llamada episódica, las precisiones fueron 63,93% en SET y 56,41% en GRID. Resetear el estado produjo cambios medios de −0,012 pp y 0,000 pp, respectivamente; permutarlo tampoco mostró una caída relevante. **No aparece evidencia de uso causal robusto de memoria**, aunque las tareas anteriores se conserven. Tampoco se demuestra routing condicionado por entrada, elección de sitios de inserción, poda aprendida, generalización a texto real/RL o dimensiones nuevas.

Las métricas absolutas no deben compararse como una carrera directa con 5.0: cambiaron semillas, particiones estructurales, tamaño del menú y presupuesto de prueba corta. Las comparaciones pareadas válidas son las realizadas dentro de 5.1.

## Recuperación y tercera pasada

El controlador alcanzó su objetivo personal en 96/96 casos, frente a 86/96 desde cero. Su mediana de pasos fue 0 porque ya conservaba las capacidades: **no es una demostración de reaprendizaje más rápido después de daño**. Con el objetivo común 80%, ambas condiciones alcanzaron 48/96 y los otros 48 casos quedaron censurados a 512 actualizaciones; las medianas entre quienes llegaron fueron 0 y 128.

Después de la tercera pasada sin aislamiento ni replay, la precisión media neuronal fue 76,84%, frente a 77,33% antes. A bajó a 89,96%, B quedó en 69,06% y C en 71,49%. Volver a entrenar sin protección puede reintroducir interferencia; recordar y conservar siguen siendo preguntas distintas.

## Recursos e integridad

El organismo neuronal usó 3.458 parámetros finales medios y un máximo comprometido de 6.028 en esta tanda. El ensemble controlador añade 69.513 parámetros compartidos, fuera del presupuesto del organismo; ridge usa 345 coeficientes, además de sus estadísticas de normalización. No se omite ese coste al discutir eficiencia del sistema completo. Las ramas con gate cerrado siguen calculándose: no se afirma ahorro por cómputo disperso.

La colección TRAIN/CAL costó 2.211.840 actualizaciones de organismos y unas 6.156 CPU-segundos sumadas entre workers. Ajustar los predictores costó 5,58 s adicionales. En conjunto, anclas, colección, evaluación y diagnóstico externo realizaron 4.362.240 actualizaciones y 195.141.632 presentaciones de ejemplos, incluyendo repeticiones y ambas llamadas episódicas. Estas cantidades no representan nuevos ejemplos independientes. Se usaron 12 procesos CPU; el benchmark técnico fue 0,66 s CPU frente a 1,26 s CUDA por 128 actualizaciones. La 5090 no era el camino más rápido para estos organismos pequeños.

Pasaron 159 pruebas distintas: 156 CPU y 3 CUDA. Se verificaron 77.121 archivos de decisión sin cambios, 32.458 checkpoints actuales, 12.091 generaciones anteriores y la separación de grupos estructurales. Los 242.635 archivos históricos verificados permanecen intactos. Dos correcciones operativas están registradas: el campo del descriptor funcional antes de aprender el controlador y el arranque spawn antes de completar evaluación. No se descartaron resultados científicos para mejorar métricas. El plan, código congelado, checkpoints y modelos quedan disponibles para reproducción.

## Conclusión

La aportación de 5.1 es real pero acotada: anticipar resultados largos mejora frente al selector corto, y el sistema identifica que la protección por congelación es conveniente en este menú. Todavía no demuestra una ventaja robusta sobre aislamiento más una buena selección, ni necesidad de un controlador neuronal complejo, ni memoria causal. La siguiente etapa debería crear y verificar oportunidades reales para reutilizar, adaptar y recordar bajo restricciones, no forzar diversidad artificial ni reentrenar sobre este examen. Véase [NEXT_STEPS.md](NEXT_STEPS.md). GALAXY.5 completa permanece abierta.
