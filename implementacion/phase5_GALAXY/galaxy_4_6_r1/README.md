# GALAXY.4.6-R1

Revisión completada: implantación emparejada, archivo funcional de programas y
selección aprendida. [Resultados y límites](RESULTS.md).

Resultado central: el selector FUNCTIONAL/RANK mejora +1,72 pp frente al mejor
ensayo corto en 32 bloques nuevos. Hay memoria causal en los programas seleccionados.
No se demuestra superioridad de ranking sobre regresión ni de la fábrica funcional
sobre uniforme. GALAXY.5 permanece sin ejecutar; los históricos no fueron modificados.

## Organización

- `PLAN.md`, `PROTOCOL_A.md`, `PROTOCOL_B.md`: criterios anteriores a sus datos.
- `src/galaxy46r1/`: código; archivos `audit_*` excluidos del proceso científico.
- `tests/`, `technical_artifacts/`: pruebas y calibración CPU/GPU.
- `artifacts/`: bancos, trazas, padres, checkpoints, selectores, sellos y decisiones.
- `auditor_artifacts/`: controles humanos, resultados exteriores, verificaciones,
  figuras e informe numérico; fuera del namespace del buscador.

La carpeta es hermana de `galaxy_4_6`, no está dentro de su entrega sellada.
El entorno es `ml-repro-pytorch`; `env.sh` hereda
el core certificado y dependencias existentes. No instalar otro entorno.

## Inspección y recuperación

```bash
source implementacion/phase5_GALAXY/galaxy_4_6_r1/env.sh
python -c \
  "from galaxy46r1.common import verify; verify('A'); verify('B'); print('Sellos correctos')"
```

Si una campaña estuviera interrumpida, estos comandos reutilizan resultados y
checkpoints; ahora que está completa no inician otra campaña:

```bash
bash run.sh implant
python -m galaxy46r1.campaign run
```

No volver a crear `freeze-a`, `freeze` o el manifiesto de entrega: son operaciones
de sellado de una sola vez. Una revisión científica nueva necesita carpeta,
namespace, protocolo y semillas nuevos, no borrar resultados para reutilizar rutas.

Para revisar la integridad sin entrenar:

```bash
python -m galaxy46r1.validate_delivery
```

No hay entrenamientos de esta revisión activos. Se conservaron pesos, optimizadores,
RNG, curvas y checkpoints intermedios. vLLM permanece apagado.
