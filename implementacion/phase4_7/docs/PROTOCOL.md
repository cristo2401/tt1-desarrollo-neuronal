# Protocolo preregistrado — Phase 4.7

Estado: **PREREGISTRADO, NO EJECUTADO**. Schema `4.7.0`.

## Pregunta científica

Phase 4.6 demostró que una política estructural aprendida y congelada puede superar a una política
aleatoria y a redes estáticas pareadas, pero falló por sobrecrecimiento en K49, pérdida de retención
en texto, coste acumulado y ausencia completa de poda. Phase 4.7 pregunta si un estimador no lineal
con incertidumbre, coste de vida explícito, contexto de complejidad y redundancia funcional corrige
esos mecanismos sin abrir Phase 5 ni eliminar seguridad transaccional.

## Cambios permitidos y congelados

- El predictor es Extra-Trees separado por acción, con IPW y límite de importancia `10`.
- La selección compara el límite inferior de una acción contra el límite superior de `NOOP` más un
  margen fijo. Fuera del soporte de descubrimiento fuerza `NOOP`.
- El contexto agrega complejidad de entrada, número de clases y tareas. K49/CIFAR continúan cero-shot;
  si su complejidad queda fuera del soporte, abstenerse es el comportamiento preregistrado.
- La redundancia usa cambio relativo de logits bajo ablación, no sólo cambio de accuracy.
- El reward combina progreso a uno y dos intervalos y resta la carga de parámetros durante la vida
  restante. Una poda segura recibe crédito de coste; una poda destructiva conserva veto y daño.
- Tras cada decisión aleatoria de descubrimiento se fuerza un intervalo `NOOP` de recuperación, para
  observar el segundo horizonte sin otra intervención estructural.
- Máximo cuatro acciones estructurales y cooldown de 60 pasos. Cap, invariancia, transferencia del
  optimizador, madurez, rollback y veto de daño siguen siendo deterministas.

No se seleccionarán hiperparámetros después de abrir evaluación. Phase 4.6 permanece inmutable.

## Integridad de datos

Descubrimiento usa únicamente Fashion `T_EVO`, train/development de Text20 y HAR. Evaluación usa
Fashion `T_META`, streams nuevos de Text/HAR y transferencia cero-shot a K49/CIFAR. Los splits
denominados `validation` y los tests oficiales no se materializan. El descriptor sellado no se usa.

## Descubrimiento

Las intervenciones `ordinary`, `dormant` y `active_control` se asignan mediante un calendario
balanceado determinado sólo por seed y familia. La política aleatoria se renormaliza sobre acciones
factibles y registra propensión exacta. Sólo los epochs aleatorios, no los `NOOP` forzados, forman el
dataset del controlador.

Para una decisión en `t`, `r_short` mide hasta el diagnóstico siguiente y `r_long` acumula además el
intervalo de recuperación. El label es:

```text
r = 0.35 * r_short + 0.65 * r_long
    - 1.50 * burden_structural_remaining
    - 2.00 * damage
```

El progreso contiene oportunidad sobre azar, `0.50 * retención`, `0.20 * adaptación` y una
penalización adicional a caídas de retención. `burden` usa el delta firmado de parámetros, la fracción
de vida restante y el cap; por eso podar puede reducir coste. Sigue siendo reward factual bajo
asignación aleatoria, no un efecto causal individual contrafactual.

Se exige cobertura total y por acción. Se reporta CV agrupada por vida sólo como diagnóstico. Luego
se congelan dataset, modelo joblib, audit JSON, código, seeds y hashes antes de evaluación.

## Evaluación confirmatoria

Ocho seeds nuevos, tres linajes y cinco familias producen 120 celdas pareadas. Cada celda ejecuta:

1. `LEARNED47_SAFE`;
2. `LEARNED46_SAFE`, controlador anterior intacto;
3. `LEARNED47_G20_LEARN`;
4. `HEURISTIC_G20_DEV` con el presupuesto estructural 4.7;
5. `NO_GROWTH`;
6. `RANDOM47_SAFE` con las mismas primitives y presupuesto;
7. `STATIC47_MATCHED`, pareada a parámetros finales de `LEARNED47_SAFE`;
8. `G20_LEARN_ONLY`.

Son 960 vidas. Se usan common random numbers dentro de cada celda y ocho workers GPU. El controlador
no se actualiza, reentrena, calibra ni selecciona checkpoint durante evaluación.

## Gate

Integridad exige 960 vidas únicas/finitas/factibles, hashes válidos, cero updates, cero commits fuera
del cap/tolerancia y ningún acceso prohibido. El pase científico exige simultáneamente:

- `LEARNED47_SAFE` supera a `LEARNED46_SAFE` y `HEURISTIC_G20_DEV` en Fashion;
- supera a `RANDOM47_SAFE` en al menos tres familias;
- es no-inferior a `NO_GROWTH` dentro de `-0.01` en K49 y CIFAR por separado;
- razón macro de parámetros-paso frente a la heurística no mayor a `1.05`;
- vence a `STATIC47_MATCHED` en al menos 50% de pares Fashion;
- poda al menos 70% de ramas dormidas, no más de 10% de activas y nunca acepta daño mayor a `0.01`.

Veredictos: `P4_7_PASSED`, `PARTIAL_POSITIVE`, `NEGATIVE_VALID`, `INVALID` o
`DISCOVERY_INSUFFICIENT`. Un fallo no autoriza ajuste post hoc; deja evidencia para Phase 5.

