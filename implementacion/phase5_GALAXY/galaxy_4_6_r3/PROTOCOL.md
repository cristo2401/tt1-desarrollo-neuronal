# Protocolo preregistrado R3

## Unidad experimental y separación

288 padres nuevos: train 64 por familia, calibration 32, evaluation 48. Cada padre aprende A durante 256 pasos; cualifica con ≥85% en A_inner. Cobertura mínima 90% por familia y conjunto, sin reemplazar fallos. B conserva 4096 ejemplos train, 1024 inner y 1024 externos; semillas nuevas y separadas. No se importan etiquetas/resultados de R1/R2, sólo los seis modelos R1 congelados como controles.

Cada candidato Q se agrupa por grafo físico canónico: layout, secuencia de operaciones y conexiones, salida; se omiten atributos numéricos, dimensiones de parámetros y estados. Hash estable con sal fija: cubos 0–5 train, 6–7 calibration, 8–9 evaluation. Así cambios de ancho o desplazamiento dentro de un mismo grafo no cruzan conjuntos. NOOP es la única excepción. Los padres y fuentes se generan independientemente, pero no se exige que sus motivos sean inéditos: separación de grafos Q no equivale a disyunción de todas las primitivas o ancestros. Se auditan hashes exactos y grupos. Esta restricción cambia la distribución respecto de R2; las comparaciones causales válidas son las emparejadas dentro de R3.

## Fábrica y presupuesto

512 programas válidos y distintos por padre, hasta 32000 intentos. Constructor G1/M1 y descriptores de R2, sin programas humanos. Archivo FUNCTIONAL para SET y SPATIAL para GRID, ocho candidatos más NOOP. Se preserva el orden de celdas de R2. Todos usan el mismo padre, RNG y stream B por fase. Probes independientes de 256 pasos con medidas a 64/128/256; final independiente de 1024 pasos. Coste lógico de decisión: 9×256+1024=3328 pasos. Entrenar todos los finales cuesta más: contrafactuales de investigación, contabilizados aparte. ALL plasticity, PRE_BODY, Q≤3072 parámetros y límites certificados heredados. Un control estático de parámetros exactamente iguales para la decisión ADAPTIVE de cada evaluación; no implica MAC idénticos.

## Selectores fijados

- SHORT: mayor B_inner a 256, desempate por orden de menú (NOOP primero).
- OLD_MSE/OLD_RANK: tres semillas congeladas R1, 322 features originales.
- MSE/RANK: misma arquitectura R1 322→64→32→1, tres semillas nuevas, 600 pasos AdamW .001, wd .0001, clip 3; targets 10×(B1024−NOOP1024). Ranking por pares dentro del mismo padre, omite empates de ≤0,5 pp; peso igual por padre.
- RESIDUAL: 333→64→32→2, cabeza por layout. 322 features, seis descriptores espaciales acotados z/(1+|z|), cinco indicadores relativos del menú (probe, distancia a media/máximo/NOOP, percentil con empates). Target 10×(B1024−B256), Huber delta 1. Tres semillas, resto igual a MSE. Predicción B256+residuo/10.
- RIDGE: por layout, features compactas enriquecidas 93, ridge λ=1 sobre pérdida media, sin penalizar intercepto. Tres bootstrap de padres de entrenamiento; predice el mismo residuo. Normalización usa únicamente train, std≥.001.
- SAFE_RESIDUAL/SAFE_RIDGE: cambia SHORT sólo si la ventaja predicha del candidato sobre SHORT menos una desviación estándar entre tres modelos es >1 pp. No es intervalo de confianza ni seguridad garantizada.
- BLEND_RESIDUAL/BLEND_RIDGE: media fija 50/50 de B256 y la predicción residual.
- ADAPTIVE: elige por familia en calibración entre SHORT, MSE, RANK, RESIDUAL, RIDGE, SAFE_* y BLEND_*. Excluye OLD. Opción elegible si ganancia media inner≥0,5 pp y percentil 10 del bootstrap de medias >0; gana mayor límite inferior, desempate por orden listado. Si ninguna cualifica, SHORT. Calibración de 32 contextos/familia, 2000 bootstraps y semilla fija. No se reutiliza para entrenar ni se busca otra regla después de evaluación.

## Hipótesis y reporte

Primaria única: ADAPTIVE−SHORT en B externo, bootstrap estratificado emparejado por contexto (10000), media de familias igual. Éxito si media≥0,5 pp, CI95 inferior>0, ninguna media familiar negativa y cobertura≥90%. Una política idéntica a SHORT no cuenta como éxito. Los contrastes reentrenado−antiguo, enriquecido−reentrenado, ranking−MSE, controles estáticos, oráculo y variantes son secundarios descriptivos, sin declarar múltiples hallazgos confirmatorios. Reportar también cada familia, tasas de cambio/abstención, pérdidas >2 pp, exactitud y regret de selección, memoria Q/all por reset/permutación, A antes/después y coste offline. Oráculo externo es optimista y no desplegable.

## Ejecución y límites

Mamba ml-repro-pytorch; 12 procesos CPU de un hilo para organismos pequeños. Benchmark técnico de predictor CPU/CUDA determina dónde entrenar los metamodelos; se registra tiempo, no se busca ocupar VRAM sin beneficio. Checkpoints de organismos cada 16 pasos y predictor cada 25, con modelo/optimizador/RNG e identidad de datos. Máximo científico acumulado 2 horas y 20 GiB, RAM libre≥12 GiB, disco≥30 GiB. Datos y resultados inmutables, aislamiento sin red ni fixtures humanos, decisiones de evaluación congeladas antes de finales. Fallos numéricos puntúan cero y no se remuestrean. No se modifica ni reinicia vLLM. GALAXY.5 permanece cerrada, también si la primaria pasa.
