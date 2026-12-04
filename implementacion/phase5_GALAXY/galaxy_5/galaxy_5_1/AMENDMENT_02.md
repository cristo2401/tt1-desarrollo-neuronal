# Arranque seguro de procesos después del aprendizaje del controlador

La colección científica de48 contextos y el ajuste/calibración del controlador terminaron. Al crear el pool de evaluación, PyTorch rechazó ejecutar autograd en hijos creados mediante fork desde un padre que ya había usado autograd. Se cambia únicamente el contexto del ProcessPoolExecutor a spawn. No se modifican datos, semillas, modelos, configuración calibrada, presupuesto, métricas ni reglas de selección.

La excepción ocurrió antes de completar trayectorias EVAL y antes de acceso externo. Los checkpoints y registros terminados se reutilizan. Se conserva el worker anterior y el sello anterior en technical_artifacts/r1_worker.py.txt y freeze_r1.json. Una prueba compara el fingerprint de un entrenamiento técnico secuencial con el mismo entrenamiento en un pool spawn, después de usar autograd en el padre. Los procesos auditor y análisis se inician por separado.
