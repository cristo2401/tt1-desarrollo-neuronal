# GALAXY.3 R3 Revisión de alcance y contrato

Revisión correctiva de GALAXY.3. No implementa ni redefine GALAXY.3.5. Mantiene el acuerdo
de `CONTINUAL_DEVELOPMENT_NORTH_STAR.md` y `galaxy_3/PLAN.md`, especialmente sus secciones 3–8.
No cambia modelos, datos, umbrales ni resultados congelados de V1, R1 o R2.

## Trabajo autorizado

1. Auditar cumplimiento del plan original, diferenciando software, evidencia y extensiones.
2. Crear una interfaz común de sólo consulta con selección explícita V1/R1, sin promover R2.
3. Validar receptor, paneles de soporte, identidad de programa, recursos y dominio de entrenamiento.
4. Excluir variables de lesión de la detección de soporte de adquisición; corregir disponibilidad
   de salidas, incertidumbre insuficiente y separación entre similitud y equivalencia.
5. Comparar los modelos congelados en los mismos 1.536 contextos transfer de R2. Usar sus
   predicciones OOF existentes para las siete variantes R2. No ajustar ni elegir un ganador.

## Comparación retrospectiva

Los resultados R2 ya se conocen: esta es una auditoría descriptiva, no un test ciego nuevo.
Se reutilizan exactamente candidatos, padres, datos, inicializaciones, 256 actualizaciones y
paneles interiores/exteriores. Sólo cambia quién ordena las cuatro opciones. Todas las reglas
revelan dos adaptaciones internas y pueden elegir NOOP. A no penaliza ni veta adquisición.
NOOP sigue aprendiendo B. El coste de extraer características/modelos se distingue del número
de adaptaciones; no se declara igualdad de cómputo global.

Se informa la referencia uniforme original y su esperanza exacta sobre las doce parejas
ordenadas posibles de cuatro candidatos. Cada pareja elige únicamente por B interno antes de
evaluar B exterior. La enumeración exhaustiva pertenece al auditor; una ejecución de la política
sigue usando dos candidatos. No se optimiza una semilla de uniforme.

Se guardan puntuaciones y elecciones antes del resumen. Los intervalos descriptivos usan
20.000 remuestreos de los cuatro linajes dentro de cada layout. Hay doce linajes, no 1.536
programas independientes. Las configuraciones tienen historias de entrenamiento distintas;
compartir la evaluación no las vuelve un experimento de entrenamiento igualado.

## Límites y verificación

La interfaz sólo admite carriers CPU float32 8×48, parejas 16 PRE_BODY/32 POST_BODY, un candidato,
AdamW y 256 pasos. Conservación es un perfil experimental; ninguna respuesta permite implantar.
La consulta de adquisición no devuelve una estimación de reparación como si observara un daño
real. Las salidas episódicas requieren tarea episódica y estado; falta de calibración se informa.
La distancia de soporte es una alarma empírica, no un detector universal de OOD.

La corrección V1 recalcula su umbral de distancia usando las mismas características de calibración
históricas, sin `d_*` y sin resultados reservados. Sus pesos y radios de efecto no se modifican.
En ambas versiones se separan las características constantes durante el ajuste de las variables:
un cambio de más de 1e−5 en una constante produce una alarma de novedad. Sólo las variables con
escala mayor de 1,000001e−6 calibran el umbral continuo, percentil 95 con mínimo 5. Se conservan
las medias/escalas de ajuste y los paneles originales de calibración; ningún resultado R2 fija
el umbral. Es una regla de soporte empírico, no una garantía estadística OOD.
El contrato nuevo debe pasar pruebas adversariales de entradas y preservación de estado/RNG.
Un helper de cuantiles no devuelve un radio finito cuando el rango conformal excede el número
de grupos; no reescribe calibraciones antiguas. Los hashes exactos describen programas, no
autorizan fusionar instancias con pesos, estado o historia diferentes.

No se entrena, no se lanza búsqueda, no hay autoarranque y no se permite avance automático.
La entrega registra explícitamente lo que sigue pendiente de validación científica.
