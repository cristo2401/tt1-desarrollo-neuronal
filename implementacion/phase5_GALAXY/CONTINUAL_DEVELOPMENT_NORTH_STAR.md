# North star — aprendizaje desarrollista continuo multi-escala

## Decisión arquitectónica

Si GALAXY supera sus gates, el sistema final no será solamente una red que continúa ajustando
pesos. Será un organismo de aprendizaje continuo capaz de aprender, evaluar, reutilizar y mejorar
las piezas con las que modifica su propia estructura.

Esta es una meta de investigación, no una afirmación demostrada por los resultados actuales.
GALAXY.2 debe producir primero el atlas causal que permita entrenar y auditar los niveles
posteriores.

## Niveles y escalas temporales

| Nivel | Función | Escala esperada |
|---|---|---|
| Fenotipo | Ajustar pesos, activar rutas, crear ramas y responder a la tarea actual | Rápida |
| Compatibilidad | Predecir qué pieza encaja, dónde, con qué efecto, coste e incertidumbre | Media |
| ADN | Convertir necesidad + genoma + contexto en un parche transaccional concreto | Media-lenta |
| Genoma | Consolidar módulos, reglas y sesgos reutilizables entre familias | Lenta |
| Primitivas | Mejorar el material básico y convertir composiciones recurrentes en piezas estables | Muy lenta |
| Homeostasis | Regular crecimiento, competencia, conservación, aislamiento, fusión y poda | Transversal |

Los niveles no deben aprender libremente al mismo tiempo. La separación de escalas es necesaria
para conservar estabilidad y atribuir causalmente las mejoras.

La [separación de responsabilidades de GALAXY.3](./galaxy_3/RESPONSIBILITIES.md) precisa que las
primitivas ofrecen capacidad de composición, no una garantía de aprender B sin olvidar A.
Compatibilidad predice esos efectos; ADN y homeostasis deciden cómo gestionarlos. Se mantiene
la conservación como meta del organismo y diagnóstico temprano, no como obligación de cada pieza.

## Ciclo de desarrollo objetivo

1. El fenotipo detecta una necesidad o limitación medible.
2. Compatibilidad estima candidatos, ubicación, efecto, coste, riesgo e incertidumbre.
3. El ADN construye un parche tipado, presupuestado, versionado y reversible.
4. El parche se inserta de forma funcionalmente neutral y se evalúa en sombra.
5. La nueva rama se adapta y compite bajo el mismo flujo y presupuesto que sus controles.
6. Homeostasis decide conservar, aislar, fusionar, podar o ejecutar rollback.
7. Sólo la evidencia repetida y transferible puede consolidarse en el genoma.
8. Las composiciones recurrentes pueden convertirse en macros o primitivas mejoradas sin perder
   su expansión verificable.

En forma compacta:

`necesidad → propuesta → inserción neutral → adaptación → evaluación causal → competencia → consolidación o rollback`

## Función de cada etapa

- **GALAXY.2 — descubrir piezas:** produce ejemplos positivos, negativos y rechazados, efectos
  causales, costes, modos de fallo y programas diversos sobre varias familias.
- **GALAXY.3 — comprender cuándo encajan:** aprende compatibilidad funcional calibrada y debe
  reconocer incertidumbre y distribución desconocida.
- **GALAXY.3.5 — comprender relaciones entre escalas:** contrasta atención relacional y refinamiento
  acotado de representaciones contra la compatibilidad base de GALAXY.3.
- **GALAXY.4 — convertir necesidad en cambio:** el ADN aprende a producir parches concretos usando
  necesidad, contexto, genoma e incentivos homeostáticos.
- **GALAXY.4.5 — revisar antes de implantar:** el ADN consulta al evaluador de compatibilidad y
  revisa propuestas bajo un presupuesto fijo, comparado con la propuesta directa de GALAXY.4.
- **GALAXY.5 — sostener un organismo continuo:** integra crecimiento, competencia entre ramas,
  consolidación, memoria, homeostasis y poda durante una vida de tareas sucesivas.

## Ampliación acordada de GALAXY.3 a GALAXY.5

Acuerdo del 15 de octubre de 2026: conservar los objetivos originales y separar las ampliaciones
en GALAXY.3.5 y GALAXY.4.5 para atribuir sus beneficios y costes. Son etapas planificadas, no
componentes ya implementados ni mejoras demostradas. GALAXY.5 sigue siendo la integración.

### GALAXY.3 y GALAXY.3.5

GALAXY.3 establece una referencia de compatibilidad para el conjunto programa candidato, punto
de inserción y contexto del organismo. Conserva typechecking, embeddings funcionales,
deduplicación, estimación de efecto, coste, riesgo, incertidumbre y detección de contextos nuevos.

GALAXY.3.5 estudia tres escalas relacionadas: dependencias entre primitivas dentro de un programa;
complementariedad, redundancia e interferencia entre programas y módulos; y relaciones de los
módulos con la tarea, capacidades previas y recursos del organismo. Compara una representación
sencilla, una relacional con atención y una con refinamiento iterativo acotado. No exige un
transformer separado en cada escala. El refinamiento en esta etapa evalúa representaciones;
la producción y revisión de parches corresponde al ADN.

### GALAXY.4 y GALAXY.4.5

GALAXY.4 aprende a producir directamente un parche tipado, presupuestado y reversible a partir de
necesidad, genoma y contexto. Debe aprender también cuándo abstenerse mediante NOOP.

GALAXY.4.5 añade el ciclo propuesta, evaluación de compatibilidad y revisión antes de la prueba
controlada. Puede revisar ubicación, conexiones, tamaño, acceso al estado o gates. El número de
revisiones y su coste total quedan limitados; una predicción favorable no sustituye la verificación
ni la evaluación en sombra. Se compara con la propuesta directa y con múltiples propuestas
independientes de presupuesto equivalente para distinguir refinamiento de simple gasto adicional.

### GALAXY.5 integra lo que demuestre utilidad

La integración estudia cómo cambian las relaciones tras implantar una pieza y al cambiar de tarea:
utilidad, interferencia, redundancia, reutilización y necesidad de conservar, aislar o podar.
Los resultados reales, incluidos rechazos y fallos, retroalimentan compatibilidad y ADN; el genoma
consolida regularidades más lentamente. No se entrenan libremente todos los niveles a la vez.

### Criterios para adoptar las ampliaciones

- Atención y refinamiento son hipótesis, no requisitos para avanzar. Si no aportan valor suficiente,
  GALAXY.5 conserva la alternativa sencilla validada; los gates científicos originales siguen vigentes.
- Medir calidad de implantación, calibración, fallos, interferencia, retención y coste completo de
  búsqueda, evaluación y revisión. Comparar recursos y datos equivalentes, no sólo precisión final.
- Separar desarrollo y evaluación reservada, evitando que variantes casi idénticas de un programa
  filtren información entre particiones. Congelar criterios antes de las nuevas pruebas decisivas.
- La atención en el evaluador o ADN no equivale a atención descubierta en el fenotipo. Los programas
  humanos sellados siguen fuera del buscador y no se convierten en plantillas de entrenamiento.
- Los pesos de atención no prueban causalidad: usar intervenciones, ablaciones y controles emparejados.
- Reutilizar infraestructura y el atlas de GALAXY.2, comprobando antes su cobertura de programas,
  contextos, intervenciones, resultados y propensiones. Cualquier dato adicional se obtiene en una
  extensión separada; este acuerdo no altera código, selección ni presupuesto de la campaña actual.

## Invariantes de seguridad científica

- Checkpoints completos, deterministas y versionados.
- Inserción neutral antes de adaptar una rama.
- Rollback exacto de pesos, optimizador, RNG, estructura y estado persistente.
- Evaluación en sombra antes de afectar la ruta productiva.
- Controles emparejados por inicialización, datos, RNG, parámetros y cómputo.
- Replay y anclas congeladas para medir olvido.
- Presupuestos explícitos de parámetros, memoria, MAC, latencia y estado.
- Una modificación no se hereda por una única victoria local.
- Compatibilidad y ADN deben registrar propensión, incertidumbre y motivo de decisión.
- Genoma y primitivas cambian más lentamente que el fenotipo.

## Evidencia necesaria para considerar que funciona

No bastará con obtener mayor precisión en una tarea. El sistema deberá demostrar que:

1. descubre mecanismos distintos y apropiados para texto/secuencias, espacio, memoria y routing;
2. conserva capacidades anteriores o las recupera con menos datos y tiempo que desde cero;
3. reduce progresivamente búsqueda, muestras y cómputo al reencontrar necesidades relacionadas;
4. reutiliza conocimiento estructural entre familias con entradas y salidas diferentes;
5. aprende cuándo no modificar el fenotipo y expresa incertidumbre ante contextos nuevos;
6. crece y poda bajo un presupuesto sin colapso ni expansión monótona;
7. atribuye las mejoras a parches concretos mediante twins, ablaciones y rollback;
8. mantiene resultados bajo semillas, orden de tareas y daños controlados diferentes.

La señal principal de acumulación estructural será que, tras recorrer múltiples familias, el
organismo necesite menos búsqueda, menos datos y menos tiempo para construir o recuperar una
capacidad útil, sin aumentar olvido ni recursos de forma descontrolada.

## Límite conceptual

El objetivo supera el continual learning convencional: se aprenden pesos, estructuras, piezas,
reglas de ensamblaje y políticas de desarrollo. El nombre operativo para esta meta es
**aprendizaje desarrollista continuo multi-escala**.
