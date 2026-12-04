# Corrección aditiva del entorno aislado

La primera sesión completó los 64 padres de réplica, 576 probes, 638 finales (incluidos 62 estáticos) y los ocho padres del piloto. Al construir el primer banco espacial se detuvo con `ModuleNotFoundError: galaxy46r2.spatial`.

Causa: el enumerador de imports del sandbox montaba sólo módulos importados al cargar `worker`; el descriptor espacial se importa de forma diferida dentro de `factory.pool`. El archivo existía y estaba congelado, pero no se montó. Las pruebas técnicas fuera del sandbox sí lo habían ejecutado; la comprobación de aislamiento original no recorrió esta ruta diferida.

Solución: `runtime_fix.py` añade exclusivamente un mount de lectura del archivo `spatial.py` ya congelado. No cambia ningún archivo del sello original, parámetros, semillas, criterios, generador, datos, resultados ni checkpoints. `resume.sh` usa este lanzador corregido. El lanzador original se conserva como evidencia, no se recomienda para futuras reanudaciones.

La nueva prueba de integración construye un banco completo de 512 programas dentro del sandbox en `/tmp`, con identidad técnica independiente y sin datos científicos. Comprueba CONTEXT/SPATIAL y la inaccesibilidad del control humano. El banco técnico se descarta con el namespace efímero.

El suplemento `artifacts/freeze_runtime_fix.json` enlaza criptográficamente con el sello original y congela esta corrección antes de generar bancos espaciales científicos. Se reanuda desde artefactos completos: no se pierde ni repite entrenamiento de la réplica. No se consultaron resultados exteriores para efectuar esta corrección. La interrupción se conserva en el registro de sesiones y se carga al presupuesto de tiempo.
