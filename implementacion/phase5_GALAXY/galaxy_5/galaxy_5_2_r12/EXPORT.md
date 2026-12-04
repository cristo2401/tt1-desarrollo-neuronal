# Formato de los identificadores al exportar

Tras sellar los 480 archivos de recorridos y los 24 de decisiones de las pruebas controladas, la primera exportación se detuvo antes de escribir una puntuación. El esquema JSON del proyecto exige claves de texto y el desglose final de precisión devolvía enteros como claves para los identificadores de contexto.

La segunda versión del lanzador conserva el código de campaña registrado. Sólo sustituye la importación del exportador de resultados y añade la comprobación de versión. El adaptador llama al evaluador original y cambia las claves enteras del desglose final a texto decimal, validando la conversión de ida y vuelta. Las cifras, los identificadores semánticos y los demás campos quedan vinculados al original. Se mantienen el código registrado y sus huellas. La entrada para reproducir la campaña es `execute_r12.py`.
