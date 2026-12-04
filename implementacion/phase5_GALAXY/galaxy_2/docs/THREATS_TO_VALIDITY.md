# Amenazas a la validez

1. **Sobreajuste al simulador.** Las arenas procedurales no representan por sí solas texto, visión o
   RL real. Por eso el gate exige familias externas congeladas.
2. **Pseudorreplicación.** Miles de candidatos de un mismo linaje no son miles de observaciones. Los
   analizadores usan el linaje como unidad.
3. **Sesgo del embudo.** Evaluar sólo élites entrena el atlas con sus propias selecciones. Se auditan
   candidatos seguros rechazados con propensión explícita.
4. **Winner's curse.** Short/medium/long comparten una búsqueda adaptativa. Frozen y external no se
   emplean para decidir promociones.
5. **Compute desigual.** Un sham puede conservar el forward y trabajo lógico sin igualar autograd,
   kernel fusion o wall time. Los controles de parámetros y MAC son separados y un no-match se
   publica como tal.
6. **Estado como fuga.** El estado es explícito, acotado y reseteable. El evaluador debe impedir
   escribir durante frozen y separar episodios.
7. **Causalidad temporal.** Sólo shifts temporales causales están permitidos; GRID y SET tienen
   contratos diferentes. No se afirma online-causalidad fuera de SEQUENCE.
8. **Deduplicación incompleta.** El SHA canónico elimina equivalencia sintáctica, no toda equivalencia
   semántica. Los descriptores funcionales ayudan, pero no reemplazan un e-graph completo.
9. **Física U autorreferente.** Una regla podría explotar escala o step. Sus entradas están acotadas,
   no recibe IDs/datos y el shield limita pasos, pero la generalización externa sigue siendo necesaria.
10. **Co-búsqueda confusa.** Buscar arquitectura y optimizador juntos impide atribución. Está prohibido
    hasta el factorial post-freeze.
11. **Artefactos humanos.** Residual/conv/memory/attention humanos podrían filtrar la respuesta. El
    wheel aislado no los contiene y el sandbox verifica módulos prohibidos.
12. **Ausencia no es cero.** Recovery no observado se guarda `null`; no se imputa como ausencia de
    daño o beneficio.
13. **Discovery retrospectivo.** Ningún resultado de esta fase, si se ejecuta, será confirmatorio. El
    template confirmatorio está explícitamente no preregistrado.
