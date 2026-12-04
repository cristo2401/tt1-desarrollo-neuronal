"""Añade el código de 8.5 después de inicializar el entorno Mamba histórico."""
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
sys.path.insert(1,str(here.parent/"phase8_5"))
if __name__=="__main__":
    if sys.argv[1:2]==["test"]:
        import pytest
        raise SystemExit(pytest.main(["-q","--disable-warnings","-p","no:cacheprovider",str(here/"test_poda.py"),*sys.argv[2:]]))
    from estudio import main
    main()
