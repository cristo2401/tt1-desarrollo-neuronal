import json
from modelos import OUT, SEEDS, Images, init, sha
import entrenar


def main():
    init()
    spec_path=OUT/'seleccion.json'
    spec=json.loads(spec_path.read_text())['adapter']
    spec['score']['lr']=.001
    # Its checkpoint directory is separate from the nine primary conditions.
    entrenar.OUT=OUT/'control_tasa'
    data=Images()
    for s in SEEDS:
        entrenar.run(data,'adapter_tasa',spec,s,sha(spec_path))


if __name__=='__main__':
    main()
