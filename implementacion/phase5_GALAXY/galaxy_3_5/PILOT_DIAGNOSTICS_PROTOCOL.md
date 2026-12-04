# Diagnósticos acotados del piloto

Selección anterior a las intervenciones: los doce bloques, ambos sitios, réplica
de datos 0, inicialización 0 y mecanismo episódico de cada layout. Son 24 contextos;
no se seleccionan por victoria, gate, precisión ni uso de estado observado.
Checkpoint de 256 pasos y diez brazos centrales: 240 trayectorias de retorno a A
de 128 updates, en clones, sin modificar el atlas. Sin estáticos de retorno.

En B episódico se conserva la primera llamada y se interviene entre llamadas:
estado natural, reset y ocho permutaciones para P, Q y ambos cuando aplican.
La misma permutación se aplica conjuntamente a todos los slots de un objetivo.
Se reportan precisión global y de segunda llamada por separado. Ausencia de
estado comprometido produce máscara no disponible, no una etiqueta causal cero.
Una memoria presente que no influye sí puede producir efecto medido cero.
Las repeticiones no son organismos independientes.

Se añade ablación postentrenamiento del gate de cada módulo presente. No es
entrenar sin el módulo, ni habilita una cabeza general de reparación. Se mide
A/B al inicio del retorno y a 64/128 updates con stream común entre brazos.
La adquisición, retención, dependencia del estado y reaprendizaje se mantienen
como resultados distintos. Todo este panel es descriptivo de desarrollo.
