# GALAXY.4.6-R2 — Replicación y descubrimiento espacial

No abre GALAXY.5 ni modifica R1. Separamos replicación, descubrimiento, presupuesto y conservación.
El éxito en memoria episódica de B no demuestra retención de A. No entrenamos un controlador nuevo con el test.

## Preguntas y recorrido

1. Replicar el selector RANK de R1 frente a BEST256 en 64 contextos nuevos, 32 SET_EPISODIC y 32 GRID_MULTISCALE. Mantener MSE; no exigir superioridad de RANK sobre MSE.
2. Aislar la cuota de memoria del archivo original: comparar UNIFORM, FUNCTIONAL original, CONTEXT sin cuota y SPATIAL con descriptores posicionales genéricos, sobre el mismo banco de 512 programas.
3. Investigar aprendizaje lento: 9×256 frente a 9×128 + 3×384, ambos 2304 actualizaciones de búsqueda. Piloto de ocho contextos elige la política; evaluación independiente.
4. Comparar con testigos sellados y arquitecturas externas pequeñas. Estos controles no son material del buscador.
5. Auditar causalidad, costes, reanudación, incertidumbre y archivos históricos; cerrar con resultados positivos y negativos.

La secuencia es pruebas técnicas → congelación → réplica → piloto espacial → elección sellada de horizonte → evaluación espacial → auditoría externa → informe.
No se retocarán umbrales, pesos, generadores ni semillas tras observar resultados.

## Decisiones metodológicas

El archivo usa diversidad de descriptores, inspirado en [MAP-Elites](https://arxiv.org/abs/1504.04909), pero aquí es una selección de un banco fijo, no una evolución adaptativa MAP-Elites.
La asignación escalonada se inspira en successive halving/[Hyperband](https://jmlr.org/papers/v18/16-558.html); no implementa el algoritmo completo ni hereda sus garantías.
Pruebas de perturbación posicional sin etiquetas sustituyen motivos humanos prefabricados. Se preservan las características originales de R1 para su predictor congelado.

## Recursos

Mamba: ml-repro-pytorch. Hasta 12 procesos CPU, un hilo cada uno, conservando margen para el escritorio. Para estos organismos pequeños se evita forzar la GPU sin una ventaja medida. La 5090 queda disponible para calibración; vLLM no se reinicia.
Límite científico: dos horas de sesión acumulada y 20 GiB. Checkpoints atómicos cada 16 actualizaciones, identidad completa y bloqueo por brazo. Reanudación desde checkpoints y etapas selladas, sin repetir resultados completos.
