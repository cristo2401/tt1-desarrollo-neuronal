# GALAXY.4 Protocolo de apertura y puente causal

Autorización del 23 de octubre de 2026: implementar GALAXY.4 y evaluar GALAXY.4.5 sólo si procede. GALAXY.5 queda excluida. Se conserva PLAN.md sin alterar los resultados históricos. La apertura es exploratoria, no un pase de gates antiguos.

## Decisiones anteriores a los resultados

36 bloques: tres layouts, capacidad mixta o igualada y seis raíces por combinación. Fold = raíz // 2. Piloto = raíces 0/1 de todas las combinaciones, doce bloques. Categorías de P rotadas y balanceadas globalmente; cada bloque tiene datos, padres y semillas propios. La P se obtiene con muestreo condicionado por recursos y función de estado, sin etiquetas de calidad.

El padre aprende A durante 256 updates con P en PRE_BODY. Q elige PRE_BODY o POST_BODY sin cambiar los pesos ni la posición de P. Es una ampliación declarada del carrier: paralelo dentro de cada sitio y composición ordenada a través del cuerpo. Cuando coinciden sitios reproduce el carrier anterior; se exige neutralidad de logits y estado público en ambos. No se presenta la comparación de sitios como cambiar únicamente una etiqueta.

Cada bloque busca con uniforme tipado condicionado por capacidad, caminata y MAP-Elites: 32 intentos, 64 updates por válido, tres mejores continuados y uno aleatorio no promovido hasta 256. AdamW, batches y criterios internos iguales. Los cortos usan el prefijo del calendario de 256 y continúan el mismo optimizador. NOOP se comparte sólo con identidad completa idéntica. En el ámbito igualado, el sampler raíz coloca una LINEAR de ancho de cuello permitido y genes aleatorios no LINEAR; la verificación debe confirmar el coste. No es muestreo uniforme de todos los programas matemáticos. Rechazos y duplicados consumen cupo.

La caminata reutiliza el último programa observado, no sólo mejoras; MAP usa celdas 8×8 de propagación funcional fuera del token perturbado y sensibilidad al estado sobre probes técnicos fijos. No usa nombres de tareas, recursos como descriptor de diversidad ni hash aleatorio. Su calidad interna es precisión B a 64, sin penalizar A ni introducir AUC implícita. Se almacenan rutas de mutación y propensiones disponibles; la probabilidad condicionada de raíces y la masa canónica permanecen desconocidas y no se usan para IPS.

Se traslada campeón por validación interna larga y un no campeón uniforme válido por método a ocho contextos nuevos: dos mecanismos del layout, dos inicializaciones y dos sitios Q. Pesos Q nuevos; los paneles de descubrimiento no se reutilizan como transferencia. Un resultado de búsqueda no cualificado no se reemplaza. Si no hay cuatro candidatos válidos no se fabrican continuaciones. No campeón no significa necesariamente descartado en la primera ronda; su selección se registra.

Cada contexto compara NOOP, seis Q y PARAM/MAC específicos de Q. Los controles MAC no disponibles no eliminan PARAM ni la pieza. Las equivalencias de controles se comparten sólo para la misma Q, inicialización y tratamiento. Inicialización del cuerpo, P, datos, calendario y optimizador coinciden entre brazos. El entrenamiento B usa 256 updates y horizonte secundario 64, con 512 ejemplos de entrenamiento y 1024 por evaluación interna/exterior. Episodios se mantienen íntegros. La precisión principal conserva el promedio de llamadas del arena; la llamada objetivo episódica se analizará por separado al diagnosticar memoria.

## Puerta exploratoria

Se compara una propuesta seguida de comprobación interna con opción NOOP, empate a NOOP. Referencias simples prefijadas: mayor capacidad, uniforme exacta sobre seis posiciones y campeón de descubrimiento de mayor validación larga. El gate exige superar la mayor media de esas tres; no se escoge un comparador débil posteriormente. La referencia cruzada obtiene el índice desde el B interno de la otra inicialización y lo comprueba con el B interno propio. Es un diagnóstico del auditor, no un resultado desplegable.

Condiciones: al menos 80 % de padres de transferencia cualificados en A (umbral 0,85), al menos 80 % de pares disponibles, oportunidad media cruzada al menos +0,5 pp y signo positivo en dos layouts. Se informa uso de P, pero no se impone otro umbral retrospectivo. Se aplica al piloto antes de ampliar y al desarrollo completo antes de ajustar el ADN. Si falla, se detienen el escalamiento, los ajustes del ADN, GALAXY.4.5 y la reserva. Los tests técnicos de código no equivalen a entrenar una política útil.

Los intervalos son bootstrap descriptivos por bloque dentro de layout, con 4000 réplicas y ponderación igual por layout. Sitios, mecanismos, inicializaciones y candidatos son medidas repetidas. Los controles estáticos y A se informan aunque sean negativos, sin cambiar el gate. No se afirma que superar este diagnóstico pruebe superioridad de un selector aprendido.

## Aprendizaje posterior condicionado

La configuración inicial fija 120 épocas supervisadas, semillas 4401/4402/4403, lr 0,001 y prior genómico con suavizado 1. El eventual ajuste on-policy tiene 96 episodios por fit, lr 0,0001, KL al supervisor 0,01 y entropía 0,001. El 20 % de obtención independiente alimenta atlas/supervisión, no un gradiente on-policy sin corrección. Techo online comparativo de 32 intentos; el tiempo común se calibrará antes de esa etapa. Estos valores se congelan sin ver recompensas futuras.

Una fase de aprendizaje necesitará su freeze propio de código, biblioteca por fold, episodios y controles antes de empezar. No se entrenarán modelos sobre datos reservados ni se promoverán pesos OOF como servicio. Un gate de puente negativo no autoriza reducirlo, rescatarlo con otro horizonte o gastar sus cupos en nuevas arquitecturas.

## Ejecución e integridad

Mamba ml-repro-pytorch y núcleo certificado importado desde el wheel aislado. Benchmark CPU 4/8/12 y CUDA 1/2, con warmup de workers y doce trabajos medidos de 256 updates con checkpoints. La elección usa tiempo, no precisión. Catálogo y probes técnicos no inspeccionan datos reservados. Las plantillas técnicas no se exportan a búsqueda.

Checkpoints atómicos cada 16 pasos, dos generaciones y estados de optimizador/RNG; horizontes 64/256 persistidos. Una interrupción reanuda el mismo tratamiento y backend. La búsqueda se reconstruye por replay de propuestas y observaciones internas registradas, comprobando identidad. Los resultados son inmutables; un fallo de infraestructura no se transforma en candidato descartado por calidad. El coordinador drena trabajos activos al pausar, no lanza nuevos fuera de sesión. Registrar esa pequeña latencia de drenaje.

Techo exploratorio de ocho horas activas, sesiones de dos horas, máximo 52 ajustes nuevos si sus puertas lo permiten; 50 GiB adicionales. Reservas mínimas: RAM 12 GiB, VRAM 6 GiB y disco libre 30 GiB. Los gastos técnicos y de implementación se separan del ledger de campaña. No se elimina historia para liberar cupos.

El usuario indicó explícitamente detener vLLM permanentemente por ahora: jarbis-vllm.service se detiene y deshabilita, sin borrar modelo ni configuración. No se restaurará automáticamente al terminar; esto sustituye la preferencia anterior de restauración temporal.
