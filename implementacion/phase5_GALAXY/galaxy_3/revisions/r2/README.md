# GALAXY.3-R2 — Calidad funcional y compatibilidad

Revisión de desarrollo del 15 de octubre de 2026. Separa la calidad de los modelos compuestos
de la conservación de capacidades. **No es una evaluación confirmatoria ni abre GALAXY.4.**

El [informe R2](./RESULTS_R2.md) recoge los 3.072 contextos completados y 133 pruebas aprobadas:
hay ventajas locales repetidas, pero no superioridad convincente del selector aprendido.

El [protocolo](./PROTOCOL.md) se fijó antes de entrenar el piloto. La
[separación de responsabilidades](../../RESPONSIBILITIES.md) explica por qué una primitiva no
tiene como objetivo propio «mejorar B sin dañar A». Aun así, un selector de compatibilidad debe
anticipar beneficios, riesgos y costes; las etapas posteriores decidirán cómo gestionarlos.

## Qué se implementó

- Catálogo nuevo de 48 programas, organizado en doce raíces con tres mutaciones locales cada una.
  Los descendientes se filtran por diferencias funcionales en probes sin etiquetas de tareas.
- 3.072 contextos pareados: modelos desde cero y transferencia A→B, dos inicializaciones,
  dos receptores y cuatro tareas por layout. Controles NOOP, parámetros y MAC.
- Probes funcionales anteriores al entrenamiento B; adquisición, retención, perturbación y
  uso causal de estado medidos por separado. Ninguna retención negativa veta la selección B.
- Seis regresores de árboles y un ranking lineal por pares. Validación cruzada por linaje y
  semilla de datos; comparaciones con selección uniforme, por tamaño y NOOP.
- Checkpoints, resultados inmutables, verificación de entradas y límite de recursos/sesión.

Los modelos base siguen siendo carriers pequeños 8×48 y las tareas son procedurales. No se
está generando todavía una arquitectura completa ni demostrando generalización a modalidades
naturales. El piloto no tiene incertidumbre calibrada para despliegue ni selector promovido.

## Ejecución y reanudación

Desde esta carpeta, usando automáticamente el entorno Mamba `ml-repro-pytorch` existente:

```bash
./check.sh
./run.sh prepare
./run.sh pilot --workers 12 --max-seconds 7200
./run.sh learn
./run.sh analyze
./audit.sh
```

Repetir una etapa reutiliza sus resultados completos. El entrenamiento guarda checkpoints
cada dieciséis actualizaciones; el ranker guarda cada época. SIGINT/SIGTERM dejan de despachar
trabajo; una interrupción abrupta puede exigir repetir lo ocurrido desde el último checkpoint.
No se deben editar las fuentes congeladas ni borrar resultados para cambiar una conclusión.
Cada invocación tiene un máximo de dos horas; no se configura autoarranque.

El paralelismo CPU se conserva del benchmark previo para estos modelos pequeños. No se necesita
ocupar toda la VRAM para acelerar este experimento. No se cerraron servicios de otros trabajos.

## Evidencia y límites

`artifacts/freeze.json` fija código, protocolo, catálogo, configuración y entrega R1.
`artifacts/learning/input_manifest.json` fija las entradas de aprendizaje. Los cuatro folds
producen predicciones fuera de entrenamiento, pero comparar configuraciones sobre esos mismos
folds sigue siendo exploratorio. Un resultado favorable aquí no equivale a superar un test nuevo.

V1 y R1 se conservan intactos. En particular, el objetivo principal de R1 ya era B sin veto A:
esta separación conceptual no convierte su problema de ranking en un éxito retrospectivo.
