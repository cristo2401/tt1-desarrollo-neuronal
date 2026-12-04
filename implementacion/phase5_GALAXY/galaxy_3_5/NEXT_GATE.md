# Punto de decisión posterior al piloto

El plan pedía medir primero coste, ruido y oportunidades; después aprobar horas,
fijar precisión y congelar el protocolo principal. Se llegó a ese punto, no al
cierre científico de toda GALAXY.3.5. No se fabricaron resultados reservados.

## Evidencia que ya permite continuar

Hay oportunidades de adquisición reproducidas entre inicializaciones y bloques,
contratos de pares probados y rendimiento computacional suficiente. Pero el tamaño
de Q explica gran parte de la utilidad operativa: ningún ensemble inicial supera
esa referencia. Eso no se corrige mirando más veces la misma reserva ni escogiendo
el horizonte que más favorece a una arquitectura.

## Revisión recomendada antes de escalar

1. Separar tres estratos reales: sin estado, lectura sin escritura y escritura/lectura
   temporal efectiva. Conservar los lectores como controles negativos, no eliminarlos
   retrospectivamente. Verificar además dependencia de la salida respecto de lo escrito.
2. Diseñar un bootstrap explícito para ramas puramente memorísticas. Probar neutralidad
   de salida y estado público, gradiente de apertura, checkpoints del estado privado
   si existe, independencia de episodios y ausencia de fuga. No implantar silenciosamente
   gates no nulos o estado precalentado en el protocolo actual.
3. Mantener ridge y regla por tamaño como referencias fuertes. El control de profundidad
   verdaderamente independiente ya se añadió como anexo; no confundir mejor MAE con
   mejor selección ni imponer atención si no justifica su coste.
4. Registrar la hipótesis y un único desarrollo acotado, versionado, con raíces nuevas.
   Si sólo mejora adquisición en SET, no atribuir generalización a memoria o a otros layouts.
5. Sólo entonces fijar la matriz principal F/E, modelos candidatos, presupuesto,
   margen práctico y precisión. No rebajar retrospectivamente el gate histórico de +1 pp.

## Presupuesto y decisiones pendientes

El piloto factorial tardó **5 min 22 s** con 12 workers CPU, más compilación/preparación
previa, análisis y diagnósticos. La colección completa usó 3.648 brazos de 512 updates;
la matriz principal proponía 256. Esos tiempos no incluyen trabajo humano de ingeniería.

Una extrapolación lineal muy provisional del techo F+E (60.864 adaptaciones después
del piloto) da unos 45 minutos de colección al mismo rendimiento; no incorpora bien
todos los costes nuevos de E, verificación, modelos, informes, contención y calibración.
**Propuesta de techo para una próxima campaña: dos horas de cómputo y hasta 30 GiB
adicionales**, con pausa y checkpoints, sujeto a confirmar alcance y aprobarlo.
No es una promesa de duración ni autorización ya otorgada después de ver el piloto.
Las reservas mínimas de RAM/VRAM/disco del plan se mantienen.

Se han usado 13 configuraciones y 117 ajustes de desarrollo. Dentro del techo
original quedan cinco configuraciones equivalentes a 45 ajustes agrupados y
18 refits finales. Una ampliación no puede reiniciar ese contador sin otro protocolo.
F y E consumirán explícitamente ese cupo; no habrá una búsqueda completa adicional gratis.

La muestra reservada propuesta tiene 24 bloques, pero la precisión aún debe
justificarse para el contraste elegido. Calibración tenía 12 bloques: sólo cuatro
por layout no permiten prometer cobertura condicional ni riesgo bajo en decisiones
seleccionadas. No se fabricarán intervalos para memoria o reparación sin soporte.

## Lo que aún no se ejecutó

- Colecciones principales F y E, cualificación empírica de uso de P establecida.
- Comparación histórica V1/R1 en su subdominio unipieza compatible.
- Refits definitivos, calibración independiente, pruebas OOD con cobertura y reserva nueva.
- Informe confirmatorio y decisión de adopción por componentes.

No se ha implementado un lanzador automático de esa campaña pendiente. Los comandos
actuales sólo ejecutan pilotos/diagnósticos registrados y rechazan usar `pilot` sobre
una cohorte principal. Este límite evita confundir infraestructura disponible con
un protocolo final ya aprobado.
