# GALAXY.3.5 R3 Resultados de selección y CNN espacial

**Campaña completada. Ninguna configuración supera el criterio exploratorio prefijado.**
Se ejecutaron 45 ajustes y se conservaron los resultados anteriores. El nuevo objetivo no mejora
la selección; la CNN obtiene una ventaja pequeña e incierta sobre el MLP con los mismos mapas.
No se abre reserva, no se promueve un evaluador y no se añaden variantes de rescate.

## Qué se probó

- D_MLP y D_ATTN: mismos encoders que C1/C4, pero entrenamiento por utilidad de las dos
  propuestas y validación interior con opción mantener P. 54 bloques, 1728 pools, tres folds
  por linaje y tres semillas. El nuevo objetivo conserva un auxiliar de predicción B/A.
- G_BASE, G_MLP y G_CNN: entrenamiento sólo en GRID, 18 bloques y 576 pools. La base usa
  las observaciones anteriores; el MLP y la CNN reciben exactamente los mismos mapas 2×4.
  La CNN está en el evaluador, no en las piezas del atlas ni en el fenotipo.
- Se reutilizan las adaptaciones A/B de R2. No se entrena nuevamente ningún organismo.

Todos los datos son desarrollo conocido; OOF separa linajes durante el ajuste, pero no convierte
esta revisión posterior a R2 en una confirmación ciega. Los intervalos son descriptivos,
agrupados por bloque y stream, sin corrección por múltiples modelos. Las diferencias están
en **puntos porcentuales**, no porcentajes relativos.

## El objetivo de decisión no mejora los controles

| Evaluador nuevo | Frente a su encoder anterior | IC descriptivo 95 % | Frente a C10 |
| --- | ---: | --- | ---: |
| D_MLP frente a C1 | −0,214 pp | [−0,407; −0,037] | −0,335 pp |
| D_ATTN frente a C4 | −0,082 pp | [−0,231; +0,044] | −0,151 pp |

D_MLP queda prácticamente igual que elegir por tamaño: −0,008 pp. D_ATTN queda +0,176 pp
frente a tamaño, con intervalo [−0,065; +0,474]; no supera a C10 y uno de sus folds es negativo
frente a tamaño. No se conserva el objetivo nuevo como sustitución superior acreditada.

Las pérdidas de entrenamiento bajan de 0,917 a 0,096 para D_MLP y de 0,961 a 0,132 para
D_ATTN, promediando los nueve ajustes. La optimización aprende el criterio en entrenamiento,
pero eso no produce mejores decisiones OOF. Es compatible con sobreajuste o mala generalización
del objetivo; no identifica por sí solo cuál es la causa. Estos números no son comparables con
las pérdidas de R2, que optimizaba una función distinta.

Los ajustes nuevos D_* son CPU y los neuronales históricos C1/C4 fueron CUDA. Se conservaron
arquitecturas, datos, semillas e hiperparámetros, pero no el backend; el contraste no permite
atribuir cada diferencia numérica exclusivamente a la función de pérdida. No hubo cambios
de backend dentro de un mismo ajuste ni sustitución de semillas.

## La CNN aporta una señal pequeña, no una superioridad demostrada

| Evaluador entrenado en GRID | Frente a tamaño | Frente a C10 en GRID |
| --- | ---: | ---: |
| G_BASE, sin mapas | +0,028 pp | −0,257 pp |
| G_MLP, mapas aplanados | +0,008 pp | −0,278 pp |
| G_CNN, mapas espaciales | +0,129 pp | −0,157 pp |

La comparación principal de arquitectura, **G_CNN frente a G_MLP**, da **+0,121 pp**,
IC [−0,027; +0,329]. El intervalo incluye cero y no alcanza +0,5 pp. Es una señal favorable
pequeña, no prueba de superioridad. G_MLP frente a G_BASE da −0,021 pp, IC [−0,235; +0,187].
Este segundo contraste cambia tanto la información como la capacidad del encoder; no aísla
el efecto de disponer de mapas manteniendo todos los parámetros idénticos.

La CNN conserva la cuadrícula real 2×4. No aplica convoluciones al orden arbitrario de
instrucciones. La representación estructural del programa sigue en el encoder de grafo.
Permutar las posiciones sólo en los mapas cambia la utilidad de G_CNN en +0,073 pp a favor
del mapa natural, IC [−0,183; +0,365]. Ese diagnóstico puede cambiar la distribución y no
demuestra uso causal robusto de la geometría.

G_MLP/G_CNN tienen 44850/45122 parámetros entrenables residentes: diferencia de 0,61 %.
No se igualaron exactamente los MAC. Son conteos de parámetros declarados, no una demostración
de que todos reciban gradiente no nulo en esta cohorte. Por ejemplo, el segundo momento de A
no existe y sus 12 canales quedan enmascarados en ambos modelos. No se añadieron pesos para
maquillar una comparación de recursos; el coste residente incluye esas posiciones del contrato.

## Adquisición, conservación y controles estáticos

D_ATTN gana +1,307 pp en B frente a mantener P, pero pierde −3,156 pp adicionales en A.
G_CNN gana +0,816 pp en B y pierde −2,084 pp adicionales en A. La política principal está
orientada a B: estos resultados no acreditan protección de memoria ni homeostasis.

Con controles estáticos de las mismas dos propuestas, D_ATTN queda −2,995 pp frente a PARAM
y G_CNN −1,087 pp; los intervalos de ambas diferencias quedan bajo cero. La cobertura es
1728/1728 y 576/576 respectivamente. Los controles MAC dan el mismo patrón. La diferencia
de dominio impide interpretar el margen menor de GRID como superioridad global de la CNN.

## Qué concluimos

1. Se implementó y comprobó una alternativa concreta, no sólo una discusión de arquitecturas.
2. En esta cohorte, cambiar la función de pérdida y añadir estos mapas/CNN no proporciona
   una mejora suficientemente robusta para reemplazar C10 como referencia de desarrollo.
3. El resultado no demuestra que ninguna CNN, objetivo de decisión o representación funcional
   pueda servir; evalúa estas implementaciones, este presupuesto y estas piezas.
4. Tampoco demuestra que las primitivas sean inútiles. Las políticas todavía mejoran B frente
   a mantener P, pero eso no equivale a superar arquitecturas estáticas ni a resolver retención.
5. La siguiente investigación debería justificar otra hipótesis independiente —por ejemplo,
   calidad/diversidad de candidatas o construcción de parches— y usar nuevos linajes antes
   de afirmar confirmación. R3 no autoriza automáticamente GALAXY.4 ni el organismo de GALAXY.5.

## Ejecución y reproducibilidad

45 ajustes completos, 120 épocas cada uno, 306 acumulados contando los 261 anteriores.
18 ajustes CPU y 27 CUDA. Se conservaron los 12 completos antes de E1 y se reanudó un ajuste
CPU parcial desde su checkpoint. La aceleración E1 separó los ledgers de workers y mantuvo
el fitter científico congelado; su prueba técnica reproduce exactamente pesos y predicciones.

El ledger registra **603 segundos, aproximadamente 10,1 minutos de sesiones activas de campaña**.
No incluye desarrollo, pruebas, auditorías auxiliares ni la espera de autorización/restauración
del servicio. No es el tiempo total de esta tarea. Se usó el entorno Mamba existente.

Pruebas: 17 nuevas del estudio, una adicional de E1 y 39 heredadas aprobadas; 12 pruebas
heredadas CUDA se omitieron en esa regresión CPU. Los 155669 archivos del manifiesto de R2
se verificaron antes y después sin cambios. El estado de restauración de vLLM se registra
por separado en `artifacts/resource_restoration.json`: servicio restaurado y `/health` HTTP 200.
No quedan ajustes ejecutándose.

Fuentes verificables: [protocolo](./PROTOCOL.md), [registro técnico](./EXECUTION_NOTES.md),
`artifacts/analysis.json`, `fit_audit.json`, `sessions.json`, `secondary_diagnostics.json`,
`execution_E1.json` y `historical_integrity_final.json`. La reserva histórica permanece cerrada.
