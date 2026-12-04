# Phase 4.85 — RL residual condicionado por genoma

Phase 4.85 corrige el conservadurismo observado en 4.8 sin relajar los límites de seguridad.
El valor secuencial aprendido actúa como mejora residual sobre el controlador 4.75: puede
contradecirlo con evidencia o usarlo como profesor cuando el retorno futuro es incierto.

El estado incluye diagnóstico, complejidad de familia y ocho rasgos fenotípicos heredables.
El currículo alterna genomas neutral y `G20-learning` por Fashion, texto, HAR, K49 y CIFAR;
KMNIST permanece completamente zero-shot. Rewards y pesos se equilibran por familia y perfil.

La campaña canónica usa el entorno `ml-repro-pytorch`. Antes de evaluar se congelan código,
entradas, controlador y protocolo. No se permite el test oficial ni un split llamado validation.
