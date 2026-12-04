# Calibración numérica GPU float32

La tolerancia provisional `1e-5` era adecuada para el MLP, pero rechazó un Net2Wider CNN correcto.
La causa observada es el cambio de kernel/orden de acumulación CUDA al pasar `conv1` de 32 a 40
canales. Aunque las dos redes son algebraicamente equivalentes, el error float32 depende del tamaño
del batch.

## Medición congelada

Se cargó el checkpoint CNN entrenado inmediatamente anterior a la mutación, se construyó el
candidato 32→40 y se evaluaron los mismos prefijos de validation:

| Batch | Max abs delta | Delta relativo | Agreement |
|---:|---:|---:|---:|
| 1 | 1.907e-6 | 3.470e-7 | 1.0 |
| 2 | 1.558e-4 | 2.657e-5 | 1.0 |
| 4 | 2.595e-4 | 2.981e-5 | 1.0 |
| 8 | 2.595e-4 | 3.003e-5 | 1.0 |
| 16 | 2.861e-6 | 3.287e-7 | 1.0 |
| 32 | 3.815e-6 | 3.526e-7 | 1.0 |
| 64, protocolo | 3.130e-4 | 3.006e-5 | 1.0 |
| 128 | 3.815e-6 | 3.194e-7 | 1.0 |
| 256 | 3.815e-6 | 3.165e-7 | 1.0 |

Se congelaron:

```text
max_abs_logit_delta <= 5e-4
relative_logit_delta <= 5e-5
prediction_agreement == 1.0
shadow loss shock <= 1e-5 en el batch fijo de 64
```

Los factores de seguridad sobre el máximo observado son 1,60 absoluto y 1,66 relativo. El loss
shock del batch de protocolo fue `-9.537e-7`. Los loss shocks de otros tamaños también cambian por
reducción float32; no forman parte del contrato porque el shadow batch está congelado en 64.

## Por qué no es una tolerancia permisiva

El commit exige simultáneamente delta absoluto, delta relativo, agreement exacto, finitud, loss
shock y un dry optimizer step válido. Un widening aleatorio conservó casualmente agreement `1.0`,
pero su delta `0.1412` excedió ampliamente el umbral y fue revertido. Así, la calibración acepta la
equivalencia numérica CNN observada sin aceptar el control ingenuo.

Datos completos: `artifacts/p2_pilot_20260819/gpu_tolerance_calibration.json`.
