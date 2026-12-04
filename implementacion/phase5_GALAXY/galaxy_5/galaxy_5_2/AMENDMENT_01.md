# Registro de un menú inviable sin sustituir la semilla

Antes de cualquier evaluación externa, 31/32 contextos completaron la campaña. G52_GRID_07 no produjo cuatro candidatos con transmisión de estado dentro del banco fijo de 128. El protocolo exige registrar ese fallo, no reemplazar semillas ni ampliar búsqueda. La implementación inicial lanzaba una excepción que impedía generar el registro final de campaña.

La enmienda conserva el banco y el fallo explícito y devuelve únicamente NOOP para ese contexto. Se ejecutan sus controles y trayectorias sin memoria; el contexto permanece en los denominadores de 16 por familia y los ocho candidatos faltantes cuentan contra la cobertura prevista de 144. El techo finito de ese menú significa techo de intervenciones disponibles, no evidencia de que todos los programas del banco sean incapaces.

No se modifica la gramática, la generación, las semillas, los presupuestos, las etiquetas, los umbrales ni los 31 contextos ya completos. No se intenta rescatar la memoria de esa semilla. Las fuentes originales factory/common/isolation están archivadas en technical_artifacts/r0_*.py.txt; el sello original permanece en artifacts/freeze.json y el sello activo será artifacts/freeze_r1.json. Los resultados previos se verifican mediante sus hashes. Esta incidencia debe figurar en el informe, incluso si el promedio final supera el criterio principal.
