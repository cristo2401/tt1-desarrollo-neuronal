# Corrección del recuento de etiquetas

El protocolo y las decisiones ya estaban sellados cuando el exportador original se detuvo en una comprobación de igualdad exacta entre medias de etiquetas. Los dos órdenes intercambian presupuestos y las operaciones con decimales se suman en distinto orden. Uno de los 120 promedios por linaje y escenario difería en 1,7764 × 10⁻¹⁵ etiquetas. El recuento entero de las 24 decisiones de cada combinación de linaje, escenario y capacidad coincide en los **240 grupos**.

El exportador corregido sustituye esa comprobación por la comparación exacta de los recibos enteros por capacidad. El lanzador verifica que esa sustitución y su importación son las dos únicas diferencias respecto al exportador sellado. Se conservan las fuentes originales y sus huellas. Los modelos, observaciones, umbrales, decisiones y criterios científicos corresponden a la ejecución original. [Comprobación entera](paired_spend.py) · [Lanzador reproducible](campaign.py)
