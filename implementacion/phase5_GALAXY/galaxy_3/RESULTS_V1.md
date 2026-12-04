# GALAXY.3 V1: compatibilidad funcional y selección en sombra

15 de octubre de 2026. Implementación y primera campaña terminadas. **La utilidad exploratoria
frente al baseline preregistrado pasa; la compatibilidad autónoma y la conservación no están
demostradas.** No se habilita GALAXY.4 automáticamente ni se declara resuelta Phase 5.

## Resultado principal y su límite

El selector aprendido, seguido de hasta dos adaptaciones de comprobación y elección con un
panel interno, gana **1,187 pp** de precisión B frente al baseline fijado en desarrollo.
El intervalo bootstrap jerárquico aproximado del 95% es **[0,148; 2,350] pp**. Cumple el criterio
registrado: estimación media ≥1 pp y límite inferior >0. El intervalo no demuestra una ganancia
mínima de 1 pp. Se condiciona a las 24 piezas reservadas, no a cualquier arquitectura futura.

El baseline seleccionado por menor MAE fue **efecto cero**. Al empatar todas sus predicciones,
su ordenación se resuelve por hash, como se fijó antes del test. Es un comparador débil para
selección, aunque legítimo según el criterio de desarrollo. En esta reserva coincide en resultado
con la regla de tamaño. No presentamos este pase como superioridad sobre todos los baselines.

Frente al muestreo uniforme, la diferencia es sólo **+0,271 pp**, con intervalo secundario no
ajustado **[−0,644; +1,292] pp**: **no hay superioridad concluyente**.

| Política, máximo dos adaptaciones | Ganancia B frente a NOOP | Cambio adicional en retención A | Elecciones de pieza / 96 |
|---|---:|---:|---:|
| Aprendida + comprobación interna | +1,190 pp | −6,703 pp | 64 |
| Uniforme + comprobación interna | +0,920 pp | −4,707 pp | 65 |
| Baseline de desarrollo | +0,003 pp | +0,012 pp | 31 |
| Regla de tamaño | +0,003 pp | +0,012 pp | 31 |
| Conservadora | 0 | 0 | 0 |
| NOOP | 0 | 0 | 0 |

La política de adquisición aceptó 64 piezas: 47 mejoraron B exterior y 17 lo empeoraron.
En **60/64 aceptaciones (93,75%)** perdió más de 1 pp adicional de A respecto de NOOP.
El perfil de adquisición no exigía conservar A; sus resultados evidencian el compromiso,
no un éxito de aprendizaje continuo. No confundir esta pérdida adicional con la pérdida total
desde el padre anterior a aprender B.

Fuente primaria: [análisis reservado](./artifacts/v1/reserved/analysis.json).
Contrastes adicionales: [auditoría posterior](./artifacts/v1/diagnostics/postrun_audit.json).

## Qué se ejecutó

| Bloque | Contextos | Propósito |
|---|---:|---|
| Histórico R1.4-R2 | 864 reutilizados | Desarrollo, nunca test virgen |
| Desarrollo cruzado | 288 nuevos | Mismas 12 piezas en cuatro tareas de cada layout |
| Inicialización de piezas | 24 adicionales | Dos repeticiones de un contexto prefijado por pieza |
| Reserva prospectiva | 768 nuevos | 24 piezas de familias separadas, 96 decisiones |
| Ambigüedad A/B | 96 nuevos | Reglas coincidentes, parcialmente conflictivas e independientes |

Total: **1.176 contextos nuevos**, más el histórico. No son 1.176 arquitecturas ni réplicas
independientes. La reserva tiene 48 celdas mecanismo–semilla; los dos receptores se promedian
dentro de cada celda. Se reutilizan ocho piezas por layout. Cada contexto conserva candidato,
NOOP y controles estáticos de parámetros/MAC; los controles idénticos no se duplican al entrenar.

Los 72 padres de desarrollo, 96 de reserva y 24 del bloque de ambigüedad calificaron en dominio
de A y daño informativo. Las tres referencias del estudio de inicialización también calificaron.
No hubo rechazos numéricos en las cuatro cohortes. Todos los resultados, incluidos negativos,
permanecen guardados; no se reemplazaron candidatos.

## Predictores y particiones

La genealogía y los datos compartidos conectan el histórico en tres grandes grupos por layout.
Se conservaron **tres folds**, sin romper parentescos para fabricar cuatro. Se ajustó con 966
filas, se calibró con 36 y se purgaron 150. La calibración tiene doce grupos de datos pero sólo
tres familias de programa; tampoco permite una garantía sobre todas las familias nuevas.

Se compararon 14 configuraciones: cero, media, recursos, programa, contexto, ridge, vecinos,
árboles y MLP de dos codificadores. Las MLP de 32/64 dimensiones usaron tres inicializaciones
y 160 épocas por miembro. El mejor modelo aprendido fue **ExtraTrees, 64 árboles, profundidad 6**.

| Modelo de desarrollo | MAE B agrupado, pp |
|---|---:|
| Efecto cero | 2,461 |
| Árboles, profundidad 6 | 2,937 |
| Árboles, profundidad 3 | 2,962 |
| Recursos + ridge | 3,225 |
| Programa + ridge | 3,657 |
| Contexto + ridge | 3,936 |
| MLP, ancho 32 | 4,448 |
| MLP, ancho 64 | 4,560 |

Los diagnósticos adicionales, sellados antes de la reserva y excluidos de la selección, dieron
MAE B de 4,076 pp para ridge aditivo programa–contexto y 3,867 pp para ridge privilegiado con
tarea/procedencia. No justifican preferir las redes neuronales. Tampoco este cruce entre layouts
identifica por sí solo una interacción causal aprendida: faltan baselines de decisión más fuertes.

Los descriptores incluyen operaciones, recursos y respuestas internas a probes. No se ha
implementado atención relacional ni un codificador completo del grafo de dependencias; eso
pertenece a la extensión GALAXY.3.5. Proximidad funcional no autoriza borrar programas como si
fueran matemáticamente equivalentes.

Detalles: [aprendizaje](./artifacts/v1/learning/summary.json),
[particiones](./artifacts/v1/learning/partitions.json) y
[ablaciones complementarias](./artifacts/v1/diagnostics/development.json).

## El ranking todavía no es fiable por sí solo

Sin la comprobación interna, la primera recomendación del modelo pierde **1,132 pp** frente a
NOOP; la primera uniforme pierde 0,287 pp. La correlación de Spearman media dentro de los pools
es **−0,092**. El beneficio de la política completa no prueba que la primera propuesta sea buena.

La ganancia frente al baseline varía: SET +1,968 pp; SEQUENCE +1,416 pp; GRID +0,177 pp.
Estos son diagnósticos descriptivos, no tres confirmaciones independientes. La auditoría guarda
también resultados por cada una de las 24 piezas.

El mejor candidato exterior del pool, escogido retrospectivamente, daría +3,275 pp sobre NOOP.
No fue accesible al selector. El regret de la política aprendida es 2,084 pp; el de uniforme,
2,355 pp. Hay margen de selección, pero esta versión aún deja bastante sin aprovechar.

En promedio sobre **todos** los candidatos reservados, sin selección, B cambia −0,136 pp frente
a NOOP, −1,151 pp frente al estático de parámetros y −1,193 pp frente al estático de MAC.
Por tanto, tampoco se demuestra superioridad general del catálogo primitivo sobre redes estáticas.

## Incertidumbre, retención y memoria

| Salida | MAE exterior | Cobertura del intervalo nominal 90% | Observaciones |
|---|---:|---:|---:|
| Ganancia B | 2,448 pp | 84,77% | 768 |
| Retención adicional A | 3,033 pp | 99,61% | 768 |
| AUC de retorno | 1,151 pp de AUC | 88,54% | 768 |
| AUC de reparación | 0,403 pp de AUC | 93,62% | 768 |
| Natural − permutado | 0,163 pp | Sin calibración suficiente | 192 |
| Natural − reset | 0,212 pp | Sin calibración suficiente | 192 |

La cobertura de B queda ligeramente por debajo del mínimo puntual propuesto de 85%, además de
por debajo del nominal 90%. Su intervalo agrupado es amplio, aproximadamente 78,13–91,15%.
La alta cobertura de retención usa un radio muy ancho: ±17,889 pp. No equivale a predicción precisa.
El error de signo B es 66,15% con comparación estricta, que cuenta cero frente a un efecto
pronosticado no nulo como desacuerdo; se conserva esa definición al interpretar el número.

El perfil conservador **rechazó las 96 decisiones**. No produjo daño porque no actuó, pero eso
no demuestra selección conservadora útil. Descartó las 104 oportunidades individuales que, a
posteriori, mejoraban B sin perder más de 1 pp adicional de A. No hay aceptaciones para estimar
seguridad condicional; permanece deshabilitado para autonomía. Hubo 48/768 consultas fuera del
umbral de soporte fijado en desarrollo.

Entre 192 pruebas episódicas: 16 efectos natural−permutado positivos, siete negativos y 169
ceros. Un MAE pequeño sobre una etiqueta tan escasa no acredita comprensión de memoria. Los
intervalos episódicos se devuelven como no disponibles, no como confianza artificial.

Las repeticiones de inicialización mostraron desviaciones de B entre 0 y 1,64 pp para los doce
contextos prefijados. Sólo hay tres inicializaciones por contexto: es un diagnóstico pequeño,
no una estimación completa de variabilidad de todo el catálogo.

## Ambigüedad A/B

Las reglas coincidentes conservan A mucho mejor que las independientes, también en los controles.
La señal de tarea no entrega la etiqueta y todos los brazos reciben la misma información.

| Relación de reglas | A retenida, candidato sin señal | A retenida, candidato con señal |
|---|---:|---:|
| Coincidentes | 93,70% | 93,13% |
| Parcialmente conflictivas | 76,90% | 77,11% |
| Independientes | 56,90% | 58,86% |

Con reglas independientes, NOOP retiene 59,03% sin señal y 61,52% con señal: la señal no vuelve
superior al candidato. El bloque ayuda a separar conflicto de objetivos y olvido, pero no elimina
el problema de conservación ni prueba routing descubierto. El acuerdo de ambos maestros sobre
entradas comunes fue 100%, 74,66% y 50,34%, respectivamente, idéntico entre señal/control.
Las curvas de retorno/reparación se conservan en los diagnósticos.

Fuente: [ambigüedad](./artifacts/v1/ambiguity/analysis.json).

## Integridad, recursos y entregables

- **113 tests aprobados**, incluidos GALAXY.2, R1.4-R2, reanudación parcial, neutralidad,
  aislamiento de probes, ausencia de panel final en características e interfaz de consulta.
- Código, protocolo, catálogo, entradas y modelos sellados. Las predicciones preceden a las
  adaptaciones reservadas; el selector sólo lee los paneles internos permitidos y registra
  elecciones antes del análisis exterior. El auditor puede calcular resultados exteriores,
  pero éstos no son entradas de la decisión.
- 48 hashes de panel por rol en reserva; conjuntos disjuntos entre roles. Familias reservadas
  separadas del desarrollo. Nunca se contaron 768 filas como réplicas independientes.
- Entorno Mamba existente. El benchmark técnico eligió CPU: 0,095 s frente a 0,140 s CUDA por
  200 pasos de un carrier pequeño. Hasta doce procesos, sin cerrar servicios, instalar entornos
  ni ocupar la GPU para una carga que resultó más lenta en ella.
- 1.400.064 actualizaciones de twins en 8.106 trayectorias únicas completas, excluyendo el
  entrenamiento del predictor. Unas 1.964 s sumadas de entrenamiento entre trabajadores: no
  son tiempo de pared. La reserva terminó unos 142 s después de su freeze. Estos tiempos no
  incluyen toda la implementación, documentación ni representan un benchmark universal.
- Aproximadamente 1,2 GiB de artefactos. Checkpoints cada 16 pasos y cada época de MLP,
  resultados inmutables y reanudación idempotente. No quedan campañas ni autoarranque activos.

Los costes de auditoría exhaustiva y de los candidatos revelados por cada política están separados.
La inferencia se mide con un benchmark posterior, marcado como tal; no se registró un cronómetro
individual del ajuste final del predictor. **No se afirma eficiencia end-to-end ni igualdad de
cómputo total** por disponer todos de dos adaptaciones. La extracción de características añade
coste, y un baseline constante puede evitarla. En el benchmark posterior, 768 inferencias
individuales del modelo tardan unos 6,08 s, frente a 0,0087 s del baseline constante. Los probes
reservados suman 51,40 s entre trabajadores. La adquisición de los candidatos revelados suma
98,54 s para la política aprendida y 81,00 s para uniforme, además de 29,82 s de NOOP compartido.
Son costes parciales reproducibles, no latencia end-to-end de un despliegue.

Fuentes: [costes de campaña](./artifacts/v1/diagnostics/costs.json) y
[costes operativos y acuerdo de reglas](./artifacts/v1/diagnostics/operational_costs.json).

La [interfaz de consulta](./interface/README.md) devuelve efectos, recursos exactos, incertidumbre
y rechazo/abstención. Es de sólo lectura y nunca implanta una pieza. La
[ficha del modelo](./MODEL_CARD.md) define su dominio y restricciones.

## Decisión y siguiente pregunta

Esta versión completa la infraestructura y una primera evaluación honesta. Hay una señal
positiva de selección **con comprobación**, pero el pase principal es estrecho frente a un
baseline débil, no se replica como superioridad frente a uniforme y el ranking autónomo falla.
La conservación y la calibración requieren trabajo adicional. Los gates de GALAXY.2 siguen
exactamente como estaban.

Recomendaría una revisión dentro de GALAXY.3 antes de un ADN autónomo: seleccionar baselines
por utilidad de decisión en validación anidada, aprender ordenaciones dentro de cada contexto,
separar explícitamente adquisición y protección, y comprobar los probes mediante ablaciones
con presupuesto total. La siguiente evaluación necesitará una reserva nueva; **esta reserva
ya no puede reutilizarse como confirmación ciega**. Ninguna de esas campañas se inició aquí.
