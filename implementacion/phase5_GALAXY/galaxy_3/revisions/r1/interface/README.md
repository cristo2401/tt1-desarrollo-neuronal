# Consulta R1 sin implantación

`CompatibilityEvaluatorR1` carga el predictor y la calibración sellados. Es un adaptador de
consulta añadido fuera de la campaña: no cambia modelos, reglas, datos ni resultados reservados.

`query(description, parent, support, piece_seed=..., lesion_seed=..., resource_limits=...,
profile="acquisition")` admite los perfiles `acquisition`, `balanced` y `conservative`.
Devuelve seis efectos, intervalos calibrados disponibles, costes certificados, score de ranking,
distancia al soporte y una recomendación provisional. Nunca realiza entrenamiento ni inserción.

Sólo admite el carrier CPU 8×48, sin pieza implantada, con 16 PRE_BODY o 32 POST_BODY. Los paneles
de soporte son `a_qual` y `b_train`. Se conserva el receptor, sus gradientes y el RNG. Un límite
de recursos excedido rechaza antes de ejecutar probes. Una descripción incoherente produce error.

`CONSIDER_SHADOW_TRIAL` no es autorización de crecimiento ni una decisión final del pool: faltan
las hasta dos adaptaciones internas y el filtro de retención que corresponda al perfil. Un score
de ranking no es probabilidad. Los intervalos no garantizan seguridad fuera de distribución.
`automatic_deployment_allowed` siempre es falso. No cargar modelos serializados de terceros.

El test en esta carpeta debe ejecutarse después de sellar el modelo, agregando `interface` al
`PYTHONPATH` de R1. La consulta no necesita GPU ni un nuevo entorno.
