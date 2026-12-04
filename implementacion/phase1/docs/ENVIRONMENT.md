# Entorno de ejecución detectado

Phase 1 reutiliza el entorno Mamba existente `ml-repro-pytorch`; la construcción no lo modificó.
La verificación del 19 de agosto de 2026 detectó:

| Componente | Versión |
|---|---:|
| Python | 3.12.13 |
| PyTorch | 2.13.0+cu130 |
| NumPy | 2.5.2 |
| Polars | 1.43.2 |
| PyArrow | 25.0.0 |
| OmegaConf | 2.3.1 |
| Hydra | 1.3.5 |
| PyYAML | 6.0.3 |
| pytest | 9.1.1 |
| scikit-learn | 1.9.0 |
| GPU del piloto | NVIDIA GeForce RTX 5090, 32 GB |
| Driver NVIDIA | 595.84 |

`torchvision` y TensorBoard no están instalados. Ninguno es requisito del núcleo: el dataset se
lee desde IDX y los dashboards futuros deben derivarse de JSONL/Parquet. `pyproject.toml`
declara rangos portables; el `manifest.json` de cada corrida registra las versiones efectivas.

Comandos de referencia:

```bash
mamba env list
mamba run -n ml-repro-pytorch python -V
CUDA_VISIBLE_DEVICES='' ./scripts/verify_foundation.sh
```

La última orden garantiza que lint, tipos, pruebas y dry-run no vean ninguna GPU.

## Convivencia con el servidor de modelos

Antes del piloto se puso en `sleep` el servidor vLLM local mediante su endpoint reversible. Su
ocupación cayó de aproximadamente 26 GB a 1,4 GB de VRAM y el contenedor siguió vivo. El estado
se consulta con `GET http://127.0.0.1:8000/is_sleeping`; se reactiva explícitamente con
`POST http://127.0.0.1:8000/wake_up`. Al cerrar el piloto permaneció dormido para no competir por
memoria con los experimentos.
