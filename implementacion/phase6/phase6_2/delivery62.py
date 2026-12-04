"""Bind the delivered report, figure and numerical closures to the reproducible campaign."""
import sys
from base62 import OUT,ROOT
from campaign_r8 import seal
from common53 import check

def delivery(create):
    end=OUT/"delivery.json"
    if create:
        deps=[OUT/"results_seal.json",OUT/"audit_seal.json",OUT/"r1/results_seal.json",OUT/"r1/audit_seal.json",
              OUT/"r1/control_curriculo/results_seal.json",OUT/"ensenanza.png",OUT/"curva_aprendizaje.json"]
        docs=["RESULTS.md","PROTOCOL.md","SENSORES.md","POCOS_EJEMPLOS.md","CONTROL_CURRICULO.md",
              "test62.py","figure62.py","delivery62.py","replicar.sh"]
        seal(end,[*deps,*(ROOT/name for name in docs)])
    check(end)
    print("Informe, figura y resultados verificados.",flush=True)

if __name__=="__main__": delivery("--create" in sys.argv)
