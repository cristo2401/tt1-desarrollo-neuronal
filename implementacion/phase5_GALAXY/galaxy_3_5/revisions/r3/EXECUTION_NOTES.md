# GALAXY.3.5 R3 Registro técnico

## Preparación y contratos

Antes de congelar fuentes, una prueba detectó que el contador esperado confundía llamadas
aplanadas con episodios: B_train[:64] contiene 32 episodios de dos llamadas, no 64 episodios.
Se corrigió la expectativa del test, no el muestreo ni las observaciones. En el panel episódico
son 128 llamadas equivalentes al receptor, 512 a piezas y tres backwards por pool. Los límites
prefijados son superiores a esas cifras. Las 17 pruebas nuevas pasan, incluyendo pureza del
receptor/RNG, normalización sin acceso al fold retenido, etiquetas retenidas envenenadas y
reanudación bit a bit idéntica. La regresión heredada en CPU pasa 39 pruebas; 12 CUDA se omiten
por ejecutar ese conjunto con GPU oculta. No se presentan como 51 pruebas ejecutadas.

Se congelaron 113 archivos antes de la extracción científica. Los 576 pools espaciales se
extrajeron con seis procesos CPU, sin entrenar organismos. Hay 18 bloques GRID y 192 pools
por fold. Los mapas son finitos y todas las filas tienen alguna variación espacial.
Los evaluadores G_MLP/G_CNN tienen 44850/45122 parámetros entrenables residentes, diferencia
de 0,61 %. Ese conteo incluye los canales ausentes enmascarados; no certifica gradiente no nulo
en cada peso de esta cohorte.

## Selección de hardware

El benchmark sintético CPU midió aproximadamente 42 ms por paso para D_ATTN y G_CNN.
CUDA rechazó el inicio por no cumplir el margen prefijado de VRAM con vLLM activo; no fue
un OOM ni un fallo de un ajuste científico. Se conserva `benchmark_cuda.log`.
No se redujo el margen ni se detuvo el servicio. La campaña comenzó en CPU con un proceso,
backend registrado y checkpoints cada época. La solicitud de detener temporalmente vLLM
no se interpreta como consentimiento mientras no haya respuesta explícita.

Los controles congelados C1/C4/C10 se reutilizan; los ajustes neuronales de R2 fueron CUDA.
Por ello el contraste del objetivo conserva datos, arquitectura, semillas e hiperparámetros,
pero no es una réplica de entrenamiento en el mismo backend. Las comparaciones internas
G_BASE/G_MLP/G_CNN sí comparten backend. Una confirmación posterior debe igualar también
esa condición. No se atribuye una diferencia CPU/CUDA a una mejora del algoritmo.

La comprobación completa del manifiesto histórico leyó 155669 archivos de R2 y no encontró
ninguno cambiado. El informe verificable está en `artifacts/historical_integrity.json`.

## Ejecución E1 tras autorización de GPU

Posteriormente el usuario autorizó detener vLLM temporalmente y restaurarlo. Se detuvo
`jarbis-vllm.service`, sin deshabilitarlo ni modificar su configuración. Se conservan los 12
ajustes CPU ya completos y el checkpoint parcial del siguiente ajuste de atención. No se
repiten ni reemplazan resultados por el cambio de recursos.

El runner técnico `execution_parallel.py` mantiene íntegro el fitter congelado y usa seis
procesos CPU independientes para terminar D_ATTN; G_BASE/G_MLP/G_CNN aún no habían empezado
y se ejecutan todos en un único worker CUDA. Un coordinador es el único escritor del ledger
global; cada worker usa un ledger privado. La prueba técnica adicional reproduce exactamente
los pesos y predicciones del fitter directo, sin escribir el ledger global desde el worker.
El propio runner y su test quedan identificados por hash en `execution_E1.json`.

El benchmark CUDA después de liberar vLLM midió 5,50/5,54 ms por paso D_ATTN/G_CNN,
aproximadamente 7,6 veces más rápido que el paso CPU sintético. No es una aceleración medida
de toda la campaña. El máximo del allocator en ese benchmark fue 659 MB, bajo el límite
de 1 GiB. El estudio de mapas conserva CPU como origen de observaciones y CUDA como backend
común de sus tres evaluadores. La comparación del nuevo objetivo se termina íntegramente en CPU.

El runner E1 conserva checkpoints por época. Ante una parada solicitada deja de admitir trabajo
pendiente y drena los ajustes ya despachados; reanudar con E1 mantiene el backend de cada modelo.

La campaña terminó con los 45 ajustes completos. El servicio vLLM se restauró automáticamente
al salir del runner; durante su compilación la primera consulta de salud cerró la conexión.
Una consulta posterior devolvió HTTP 200. Se conservan ambos estados en el registro de recursos.
