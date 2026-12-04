# Protocolo de reproducibilidad

## Fuentes de identidad

Cada corrida registra hashes SHA-256 de configuración resuelta, dataset, split y arquitectura;
versiones de Python/PyTorch/CUDA; semillas; host; comando y estado Git si existe. Los hashes se
calculan sobre JSON canónico o bytes de archivo, no sobre `repr()` de objetos.

## Semillas

Se mantienen separadas las semillas de Python, NumPy, Torch CPU, Torch CUDA y DataLoader. El
modo de referencia usa `num_workers=0`, ausencia de augmentation y algoritmos deterministas.

## Datos

- Los 60 000 ejemplos oficiales de entrenamiento se dividen 70/15/15 de forma estratificada.
- El test oficial de 10 000 ejemplos se conserva como `sealed_test`.
- Los índices se persisten en JSON junto a sus hashes.
- `FMNIST_SPLIT_5X2` usa pares `(0,1)`, `(2,3)`, `(4,5)`, `(6,7)`, `(8,9)`.
- El código rechaza `sealed_test` como split de entrenamiento.
- `benchmark_suite_manifest.json` registra shapes, distribuciones y SHA-256 de MNIST, KMNIST,
  K49, CIFAR-10 y CIFAR-100. Sus tests oficiales también son solo de evaluación.

## Checkpoint/resume

Un checkpoint contiene modelo, optimizer, scheduler opcional, scaler opcional, trainer state,
consumo acumulado de recursos, arquitectura, hashes de configuración/arquitectura, tarea y
estados RNG. Al cargar, los hashes esperados se validan antes de restaurar estados. El sampler
de entrenamiento deriva cada permutación únicamente de `(seed_dataloader, epoch)`, por lo que
un reinicio puede reconstruir el orden del epoch y saltar exactamente los batches ya procesados.

Además de los checkpoints periódicos, cada `fit` persiste obligatoriamente el estado final de la
tarea aunque el último paso no coincida con el intervalo. La prueba autorizada de equivalencia
continua vs. reanudada ejecuta actualizaciones reales y confirma igualdad exacta de todos los
tensores finales tras reanudar en un límite de época.

## Observabilidad

`events.jsonl` es append-only y ordenable por `timestamp_ns`; las métricas densas se almacenan en
partes Parquet con esquema estable. Un checkpoint no sustituye el log, y el log no sustituye el
checkpoint.

El trainer registra `loss`, `accuracy` y `balanced_accuracy` por época. La opción
`evaluate_every_steps` ejecuta validación periódica real, y cada cierre de época produce
`TRAINING_EPOCH_COMPLETED`. El piloto de tres semillas se audita con:

```bash
PYTHONPATH=src mamba run -n ml-repro-pytorch \
  python scripts/audit_training_pilot.py --project-dir . \
  --registry artifacts/p1_pilot_20260819/registry.json
```
