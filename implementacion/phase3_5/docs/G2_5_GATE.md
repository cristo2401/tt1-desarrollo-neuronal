# Gate G2.5 — crecimiento causal a escala

**Estado final:** `TECHNICALLY_APPROVED_SCIENTIFICALLY_QUALIFIED` (2026-08-20).

El gate es previo al entrenamiento poblacional de Phase 4. Exige:

- cero NaN/Inf, corrupción de optimizer, violaciones de presupuesto o acceso prematuro al test;
- cinco semillas completas para las cinco condiciones pareadas;
- mutaciones exactas y checkpoints restaurables;
- crecimiento adaptativo en al menos cuatro semillas, o una explicación reproducible de por qué la
  señal decidió no crecer;
- evidencia de ventaja frente a `STATIC_SMALL`;
- comparación interpretable con tamaño final, cómputo y calendario yoked;
- mediciones de parámetros, MACs, VRAM y GPU-seconds;
- conclusión explícita positiva, parcial o negativa, sin convertir seguridad en superioridad.

La aprobación técnica no implica que el controlador sea óptimo. La aprobación científica requiere
que el resultado no pueda explicarse solamente por más capacidad o más cómputo.

## Resolución

La parte técnica queda aprobada:

- 25/25 vidas canónicas completas, cinco semillas y cinco condiciones;
- 25 mutaciones comprometidas, sin rollback, NaN/Inf, corrupción de optimizer ni violaciones de
  presupuesto;
- restauración exacta de checkpoints y una sola apertura del test después de congelar el análisis;
- mismo hash de configuración normalizada, split, protocolo y código entre todas las vidas;
- `YOKED_COMPUTE` igualó exactamente MACs y anatomía; `STATIC_COMPUTE` quedó a ≤0,165% de los MACs;
- pico observado de VRAM: 0,138 GiB atribuibles al proceso de entrenamiento.

La parte científica queda calificada, no plenamente aprobada:

- `ADAPTIVE` supera claramente a `STATIC_SMALL` en validation (+7,14 pp) y test (+6,20 pp);
- frente a `YOKED_COMPUTE`, conserva ventaja final en validation (+1,34 pp) y test (+1,31 pp), con
  IC95% positivos: el momento diagnóstico aporta información al endpoint;
- esa misma comparación tiene AUC de aprendizaje inferior (−1,13 pp): la política adaptativa tarda
  en conceder capacidad;
- frente a `STATIC_COMPUTE`, la diferencia final es +0,48 pp en validation y +0,41 pp en test, pero
  ambos IC95% cruzan cero; no hay evidencia de superioridad más allá del cómputo igualado;
- `STATIC_FINAL` obtiene mayor accuracy, pero consume 29,09 frente a 15,15 billones de MACs.

Por ello, G2.5 permite avanzar a Phase 4 como motor técnicamente confiable y como señal científica
prometedora. No autoriza afirmar que el crecimiento adaptativo sea globalmente superior. La deuda
principal es mejorar rapidez/criterio del controlador y repetir en una arquitectura convolucional o
modular antes de generalizar la conclusión.

## Resolución de la extensión multidominio

La campaña posterior añadió 150 vidas sobre texto, señales temporales, visión desequilibrada, visión
difícil y RL. Mantuvo integridad técnica completa y abrió cada uno de los seis tests exactamente una
vez. CIFAR-100 sí mostró ventaja de endpoint frente a `STATIC_SMALL`, `STATIC_FINAL`,
`STATIC_COMPUTE` y `YOKED_COMPUTE`, con IC95% pareados positivos. K49LT mostró ventaja sobre tamaño
pequeño y cómputo, pero no aisló timing. Texto/HAR produjeron abstención reproducible. CartPole y
Acrobot quedaron inconclusos por alta varianza; Acrobot expuso daño de mutaciones agresivas.

El estado ampliado es `TECHNICALLY_APPROVED_SCIENTIFICALLY_DOMAIN_QUALIFIED`: mejora la evidencia
para visión difícil, pero no convierte el mecanismo en una política universal. Véase
[MULTIDOMAIN_REPORT.md](MULTIDOMAIN_REPORT.md).
