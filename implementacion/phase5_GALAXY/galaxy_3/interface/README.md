# Consulta de compatibilidad V1

`CompatibilityEvaluator` carga exclusivamente el modelo local sellado. La interfaz se añade
como adaptador de consulta: no interviene en la elección del modelo ni en la campaña reservada.

`query(description, parent, support, piece_seed=..., lesion_seed=..., resource_limits=...,
profile="acquisition")` recibe un genoma verificable, receptor CPU y los paneles `a_qual`
y `b_train`. `description` conserva el ancho y el punto de inserción. El contrato actual está
limitado al carrier 8×48, los receptores estudiados y 256 actualizaciones AdamW.

Devuelve recursos calculados exactamente, seis efectos previstos, intervalos cuando existe
calibración, distancia al soporte y una recomendación provisional. `profile="conservation"`
exige límites de beneficio y retención más estrictos. Los límites de recursos se nombran con
los campos del estimador certificado; un límite excedido impide ejecutar probes.

`CONSIDER_SHADOW_TRIAL` significa que puede considerarse una prueba controlada, **no insertar
la pieza en un organismo**. `automatic_deployment_allowed` siempre es falso en esta versión.
El adaptador no entrena, no genera bloques y no cambia pesos, estado ni RNG del receptor.

Los errores de tipo/identidad se propagan; no se convierten en aprobaciones. Los fallos de
probes y límites duros producen rechazo. No cargar modelos serializados de terceros.

La prueba `test_contract.py` comprueba consulta sobre un receptor aprendido, seis salidas,
ausencia de mutación y rechazo por presupuesto. Los resultados científicos y restricciones
de uso se documentan en el informe de la carpeta superior.
