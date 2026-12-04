# Corrección técnica previa al aprendizaje del controlador

La revisión del esquema de features detectó que el descriptor funcional heredado publica `vector`, no `mean`. El adaptador inicial rellenaba esas diez features con ceros; el descriptor espacial sí usa `mean` y estaba correcto. Se sustituye el acceso tolerante por acceso estricto y se añade una prueba de correspondencia y rechazo del campo ausente.

La campaña se pausó durante la construcción de bancos, antes de crear la colección científica de resultados cortos/largos, ajustar modelos, calibrar o evaluar políticas. Se reutilizan exclusivamente anclas y bancos independientes de este adaptador. No se cambian semillas, presupuestos, hipótesis, selección ni criterios de éxito. Los resultados técnicos anteriores quedan bajo su namespace; las nuevas pruebas usan un namespace técnico distinto.

El manifiesto inicial y el adaptador inicial se conservan en `technical_artifacts/freeze_r0.json` y `r0_control.py.txt`. El nuevo sello se crea antes de reanudar. Esta corrección restituye las features descritas en el protocolo; no responde a un resultado científico desfavorable.
