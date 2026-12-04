# Phase 4.86 — Genoma de control y transferencia selectiva

Phase 4.86 convierte el resultado parcial de 4.85 en dos mecanismos comprobables:

1. un **genoma de control** elige, por familia y perfil heredable, entre los controladores
   congelados 4.75, 4.8, 4.85-offline y 4.85-curricular usando utilidad ajustada por costo;
2. un **FQI de replay selectivo** conserva toda la experiencia heredada y sólo incorpora la
   experiencia curricular cuya transferencia fue positiva en desarrollo.

La selección utiliza exclusivamente las vidas ya congeladas de 4.85 como desarrollo. La
evaluación emplea semillas nuevas e incorpora MNIST `train-only` como familia cero-shot fresca.
Nunca se abre un test oficial ni un split llamado validation.

La campaña se ejecuta en `ml-repro-pytorch`, con ocho shards GPU reanudables. El controlador,
el protocolo, el código, las entradas y las rutas aprendidas se congelan antes de evaluación.
