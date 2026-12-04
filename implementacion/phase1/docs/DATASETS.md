# Suite local de datasets

La suite separa pruebas baratas de formato, cambio de dominio, desbalance y escalamiento RGB. La
descarga no autoriza entrenamiento ni acceso repetido a los tests oficiales.

| Dataset | Tamaño | Aporte previsto | Fase de uso |
|---|---:|---|---|
| MNIST | 60k/10k, 28×28 gris | sanidad y regresiones rápidas | smoke tests |
| Fashion-MNIST | 60k/10k, 28×28 gris | benchmark canónico + Split 5×2 | Phase 1–3 |
| KMNIST | 60k/10k, 28×28 gris | cambio de dominio con la misma interfaz | transferencia |
| Kuzushiji-49 | 232.365/38.547, 49 clases | desbalance y balanced accuracy | regulación futura |
| CIFAR-10 | 50k/10k, 32×32 RGB | generalidad convolucional | validación posterior |
| CIFAR-100 | 50k/10k, 100 clases | class-incremental y 20 superclases | experimento principal posterior |

Fuentes:

- MNIST: página original de Yann LeCun; la descarga usa el mirror público de CVDF porque el host
  original no respondió, manteniendo los MD5 conocidos del original.
- Fashion-MNIST: repositorio oficial de Zalando Research.
- KMNIST/K49: servidor oficial de CODH enlazado por `rois-codh/kmnist`.
- CIFAR-10/100: página oficial de Alex Krizhevsky, University of Toronto; se usa el formato binario
  y los MD5 publicados.

`data/benchmark_suite_manifest.json` registra shapes, distribuciones y SHA-256 reales. Los archivos
permanecen ignorados por Git. El test oficial de cada familia es `evaluation_only`; los futuros
splits de validation/meta se derivarán exclusivamente del train oficial y tendrán hashes propios.

`BenchmarkSuiteRepository` ofrece una interfaz común `official_train`/`sealed_test`, entrega tensores
NCHW normalizados a `[0,1]` y permite elegir etiquetas fine (100) o coarse (20) en CIFAR-100. No
descarga implícitamente ni crea splits ocultos.
