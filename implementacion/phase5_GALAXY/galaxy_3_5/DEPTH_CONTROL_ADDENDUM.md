# Control de profundidad independiente — anexo de desarrollo

La auditoría de implementación detectó que `depth_control` repite una celda sin
atención con pesos compartidos: es control de reciclaje **sin atención**, pero no
el control sin reciclaje solicitado por el plan. No se reetiquetan sus resultados.

Se añade una única configuración, `unshared_depth`, con tres celdas sin atención
y pesos independientes, el mismo encoder, dimensión 32, pérdida, etiquetas,
normalización, tres folds, tres semillas y 120 épocas. El anexo se registra después
de conocer el diagnóstico inicial; es desarrollo, no confirmación ni rescate del
resultado principal. No cambia catálogos, predicciones o modelos congelados.
Es la configuración 13: nueve ajustes adicionales, total 117 de los 162 permitidos
para desarrollo; siguen disponibles 45 ajustes y 18 refits dentro del techo original.
No hay igualdad exacta de parámetros/FLOP: se publica tamaño y tiempo medido.
