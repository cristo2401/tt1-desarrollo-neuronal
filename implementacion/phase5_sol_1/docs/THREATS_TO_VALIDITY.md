# Amenazas a la validez

## Contaminación adaptativa

Las seis familias 5.86–5.89 y los holdouts SOL V1–V12 ya guiaron decisiones. Cualquier
resultado sobre ellos es descubrimiento retrospectivo, aunque no exista fuga train/test.

## Identidad de tarea encubierta

Shapes, número de clases o estadísticas pueden revelar la familia. Los adapters/heads pueden
usar interfaz, pero el controlador no recibe esas claves. Se audita invariancia al renombrar
y se añade una evaluación leave-one-layout/family-out.

## Capacidad frente a mecanismo

Todos los brazos contienen el mismo supernet residente. Además se igualan parámetros
activos, training MACs e interacciones; probes y entrenamiento del controlador se cargan al
presupuesto SOL.1. Los controles param-matched y compute-matched son distintos.

La igualdad de recursos sólo puede afirmarse en el piloto que emite perfiles y recibos
exactos. Capability, evolución, ecología y RL que conserven la etiqueta
`PROXY_UNMATCHED` no se reinterpretan como equal-compute por el solo hecho de ejecutarse en
la misma GPU.

## Reward hacking

El controlador podría generar churn, abrir todos los gates o explotar el probe. Existen
límites duros, `NOOP`, comparación contrafactual, quarantine, límites inferiores y datos
prequentiales de un solo uso. META nunca se usa como reward continuo.

## No estacionariedad

El fenotipo cambia mientras aprende el regulador. Replay conserva versión de política,
propensión y snapshot; la política conservadora sólo actúa en soporte. Los efectos se
revalidan desde checkpoints comunes.

## Herencia oculta

Heads, adapters, optimizer, replay DQN, memoria episódica, estados recurrentes, IDs y
ejemplos no se heredan. El replay factual CQL sí es un componente explícito del tratamiento
de controlador en `FULL`/`CONTROLLER_ONLY`; se deduplica y no vuelve a inflar soporte al
reentrenar. Snapshots por componente y diffs exactos prueban que un cuerpo fresco sólo cambia
en el tratamiento autorizado.

## Fugas temporales

Conv1d y atención temporales deben ser causales por construcción y Jacobiano. La memoria se
namespacia por episodio/tiempo, no puede leer escrituras futuras y se resetea. La Conv1d
simétrica histórica no se reutiliza para afirmar online causality.

## Contenedores históricos no sellados físicamente

Los cuatro archivos preparados de texto/HAR/K49LT/CIFAR100 conservan train, development y
validation dentro del mismo storage legado. La API SOL.1 verifica primero su SHA, abre con
`weights_only=True` y `mmap=True`, materializa/clona sólo índices TRAIN o
INTERNAL_DEVELOPMENT y descarta el mapping; nunca ofrece un selector validation/test. Esto
evita consumir los ejemplos prohibidos, pero no equivale a un sharding físico independiente
y se declara en cada auditoría.

## RL real frente a imitación de acciones

Una cabeza que predice la acción de una política aleatoria no mide reinforcement learning.
El bloque ecológico general conserva esa tarea únicamente como señal supervisada interna y
la etiqueta como tal. Las afirmaciones de retorno usan un piloto separado: DQN elige
acciones online en CartPole/Acrobot y PPO sólo cambia la estructura a intervalos lentos.
Sus actualizaciones y costes se reportan por separado.

Como ambos ambientes pueden entregar recompensa constante por paso, sumar un bloque fijo no
identifica desempeño. El PPO estructural usa sólo retorno episódico completado normalizado
por horizonte; los episodios parciales quedan censurados, el crédito es demorado y todos los
relojes de entrenamiento se fijan en cero. `REUSE`, `MATURE` y `PROTECT` permanecen
enmascarados en este piloto porque aún no tienen estado propio allí.

## Afirmaciones mecanísticas excesivas

- routing de una macro no es composición;
- atención del regulador no es capacidad atencional del fenotipo;
- slots sin writes no son memoria;
- T2 no se asume mejor;
- un efecto promedio no borra una familia catastrófica;
- seleccionar una política después de discovery no la convierte en confirmación.

## Comparabilidad histórica

Métricas publicadas de Phase 5/5.85/5.86/5.89 y SOL no son controles directos. Se portan o
reproducen en un runner común; donde eso sea imposible se etiquetan como referencia
histórica descriptiva. El bridge 5.89 no sustituye al cuerpo original.

## Paralelismo

Más seeds simultáneas aceleran, pero pueden alterar kernels, memoria y orden. Cada run tiene
generador propio y no comparte modelo/optimizer. Se verifica replay determinista y se
registra cualquier excepción a reproducibilidad byte-exacta.
