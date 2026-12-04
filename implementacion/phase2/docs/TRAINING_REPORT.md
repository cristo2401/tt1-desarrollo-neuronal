# Informe de entrenamiento y análisis — Phase 2

## Pregunta experimental

Phase 2 no intenta aún aprender cuándo mutar. La pregunta es más básica: ¿podemos cambiar la
anatomía de una red entrenándose, transferir pesos y AdamW, controlar la discontinuidad, revertir
un candidato malo y producir evidencia reproducible? El piloto responde **sí**. La pregunta más
fuerte —si el desarrollo dinámico mejora el aprendizaje— queda abierta.

## Protocolo

- Dataset: Fashion-MNIST ya descargado por Phase 1.
- Split inmutable: 42.000 train, 9.000 validation y 9.000 meta; el test oficial permanece sellado.
- Modelo inicial: MLP `[784, 128, 64, 10]`, 109.386 parámetros, idéntico a Phase 1.
- Entrenamiento: AdamW, `lr=3e-4`, `weight_decay=0.01`, batch 128, 20 epochs, 6.580 updates.
- Mutación principal: update 1.000, después de `optimizer.step`, con gradientes limpiados y
  checkpoint temporal disponible.
- Shadow: primeros 64 ejemplos fijos de validation; nunca test.
- Evaluación: cada 500 updates y al final.
- Repetición: tres perfiles de seed (`seed_a`, `seed_b`, `seed_c`) y CUDA determinista en una
  NVIDIA GeForce RTX 5090.

## Panel principal

Las desviaciones son desviaciones estándar muestrales entre tres seeds.

| Condición | Accuracy final | Loss final | AUC entrenamiento | Params | FLOPs | GPU-s |
|---|---:|---:|---:|---:|---:|---:|
| `STATIC_MATCHED_160` | 88.281% ± 0.214 pp | 0.33018 | 0.86831 | 136.554 | 721.405 G | 5.470 |
| `WIDEN_ZERO_NEW_MOMENTS` | 88.333% ± 0.202 pp | 0.32981 | 0.86805 | 136.554 | 700.131 G | 5.454 |
| `WIDEN_RESET_OPT` | 88.174% ± 0.198 pp | 0.33264 | 0.86682 | 136.554 | 700.131 G | 5.407 |
| `WIDEN_COPY_PARENT_MOMENTS` | 88.085% ± 0.161 pp | 0.33481 | 0.86663 | 136.554 | 700.131 G | 5.405 |
| `WIDEN_SPLIT_PARENT_MOMENTS` | 88.130% ± 0.168 pp | 0.33395 | 0.86677 | 136.554 | 700.131 G | 5.485 |
| `STATIC_MATCHED_ADD_167` | 88.370% ± 0.026 pp | 0.33174 | 0.87087 | 142.497 | 752.819 G | 5.717 |
| `ADD_BLOCK_ZERO` | 88.341% ± 0.036 pp | 0.32651 | 0.86918 | 142.410 | 725.520 G | 6.859 |

Como referencias externas al panel, las tres seeds canónicas de Phase 1 obtuvieron:

| Baseline Phase 1 | Accuracy final |
|---|---:|
| MLP pequeño, 109.386 params | 88.167% ± 0.106 pp |
| MLP grande | 89.356% ± 0.236 pp |
| CNN | 91.893% ± 0.326 pp |

## Qué dicen los datos

### 1. El crecimiento es seguro, no mágicamente mejor

`WIDEN_ZERO_NEW_MOMENTS` termina `+0.052 pp` sobre el estático de 160 unidades en media pareada,
pero gana sólo una seed y pierde dos. Consume 97,05% de sus FLOPs porque los primeros 1.000 updates
usan la red pequeña; sus `5.454 GPU-s` son prácticamente iguales a los `5.470 GPU-s` del control.
La lectura correcta es equivalencia práctica con menor cómputo estimado, no superioridad.

Frente al MLP pequeño de Phase 1, el widening mejora `+0.167 pp`, pero esa comparación mezcla el
efecto estructural con 27.168 parámetros adicionales después del update 1.000. Por eso el control
primario es el estático de 160, no el pequeño.

### 2. La política AdamW inicial debe ser `ZERO_NEW_MOMENTS`

Fue la mejor media entre las cuatro políticas. Contra ella, reset, copia y split pierden
aproximadamente `0.159`, `0.248` y `0.204 pp`, respectivamente. Con sólo tres seeds esto es una
decisión de ingeniería, no una conclusión estadística definitiva. La política además tiene la
semántica más conservadora: preserva el estado de parámetros/slices existentes e inicializa en
cero únicamente los nuevos grados de libertad.

Todas las políticas recuperaron la loss dentro de la primera ventana observable de 50 updates.
Las razones post/pre del gradiente quedaron entre `0.91` y `1.18`; no hubo explosión, NaN ni estado
huérfano. En `ZERO_NEW_MOMENTS`, el shock medio de loss fue `+0.00315` y la razón de gradiente
`1.083`.

### 3. El bloque residual es correcto, pero no aporta ventaja todavía

`ADD_BLOCK_ZERO` tiene delta inmediato exactamente cero, loss final algo menor y buen AUC. Sin
embargo, comparado con el estático de 167 unidades —142.497 vs. 142.410 parámetros, diferencia de
sólo 0,061%— termina `-0.030 pp` en media pareada: cero victorias, un empate y dos pérdidas. Además
usa 20% más GPU-s aunque 3,63% menos FLOPs estimados, señal de que este bloque pequeño aprovecha
peor la GPU. Se conserva como operador seguro, no como mejora demostrada.

### 4. El rollback sí protege la trayectoria

- Una poda aproximada de 96/128 unidades produjo `max_abs_delta=11.269` y agreement `0.4375`.
- Un widening con unidades nuevas aleatorias produjo `max_abs_delta=0.1412`.

Ambos candidatos fueron revertidos. Sus modelos finales, incluido el control round trip, son bit a
bit iguales al `STATIC_SMALL` no mutado. Esto prueba no sólo igualdad inmediata, sino continuidad
del entrenamiento después del rechazo.

### 5. Generalidad, estrés y memoria

El widening CNN 32→40 hizo commit con agreement `1.0`, dry optimizer step aprobado y delta máximo
`3.130e-4` bajo el batch shadow congelado. La escala mayor que en MLP proviene de kernels CUDA
float32 dependientes del batch y está documentada por separado.

Un run de estrés hizo cinco commits (dos widen, dos prune y un add-block), terminó finito y registró
un delta máximo de `3.815e-6` y 72,61 MiB de VRAM peak. Una auditoría adicional partió de un
checkpoint entrenado y ejecutó diez round trips: 20/20 commits, logits/modelo/AdamW exactos y
`0 bytes` de crecimiento entre el primer y el décimo ciclo caliente.

## Equal-budget y equal-compute

- Widen: mismo máximo de 136.554 parámetros que `STATIC_MATCHED_160`, 97,05% de sus FLOPs y
  accuracy media prácticamente idéntica.
- Add-block: 142.410 vs. 142.497 parámetros, 96,37% de los FLOPs del control estático, pero mayor
  GPU-s por peor eficiencia del patrón de ejecución.
- El auditor conserva los brackets de validación estáticos inmediatamente inferior y superior al
  presupuesto FLOP de cada run; no interpola accuracy porque la curva es ruidosa.

## Integridad y reproducibilidad

El auditor recarga 27 runs registrados (21 core y seis controles), todos los checkpoints finales y
25 checkpoints posteriores a mutaciones. Verifica config, step, optimizer, finitud, hash final,
historia de arquitectura y cadena de eventos. Sólo existe un hash de dataset y uno de split. Hay
cero métricas del test sellado. Phase 2 también reproduce exactamente los 102 valores métricos y
los seis tensores del control pequeño de Phase 1.

## Limitaciones

- Tres seeds sirven para un piloto, no para afirmar significancia o equivalencia estadística.
- Sólo se entrenó el panel principal en Fashion-MNIST y con una mutación principal en el update
  1.000; falta barrer tiempos, tamaños y otros datasets.
- La CNN de generalidad prueba el morfismo, no busca competir con el baseline CNN de Phase 1.
- GPU-s en redes tan pequeñas tiene ruido y efectos de eficiencia de kernels; FLOPs y GPU-s deben
  leerse juntos.
- La evaluación cada 500 updates limita la resolución de `steps_to_threshold` y equal-compute.
- No existe aún decisión autónoma. Diagnóstico, homeostasis y controlador corresponden a Phase 3.

## Decisión para continuar

`G1` se aprueba. Para Phase 3 se congela `ZERO_NEW_MOMENTS` como política inicial y se mantienen
`ADD_BLOCK`, poda y políticas alternativas como ablaciones. La hipótesis de beneficio adaptativo
permanece abierta: Phase 2 aporta el mecanismo confiable con el que podrá probarse sin confundir
una mejora real con corrupción de estado o gasto de recursos no medido.
