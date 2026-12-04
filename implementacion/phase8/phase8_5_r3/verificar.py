"""Comprueba artefactos y reconstruye fuera del proceso que hizo la exportación."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from redes import DOSES, HERE, OUT, ROOT, RUNS, from_checkpoint, inputs, repository, subset
from resumir import aggregate


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def verify():
    reg=json.loads((OUT/"registro_arena.json").read_text())
    assert all(digest(ROOT/p)==h for p,h in reg["hashes"].items())
    assert aggregate()==json.loads((OUT/"arena_resumen.json").read_text())
    design=json.loads((OUT/"seleccion.json").read_text())
    assert design["protocol"]==digest(HERE/"PROTOCOLO.md")
    exam=json.loads((OUT/"redes.json").read_text())
    assert exam["selection_sha256"]==digest(OUT/"seleccion.json")
    k=DOSES.index(design["selected"])
    for run in RUNS:
        ref,file=from_checkpoint(run)
        assert digest(file)==design["runs"][run]["checkpoint"]
    run=RUNS[0]
    repo=repository()
    assert (design["dataset"],design["split"])==(repo.dataset_hash,repo.manifest.split_hash)
    ref,_=from_checkpoint(run)
    indices=design["runs"][run]["paths"]["daño"][k]
    reduced=subset(ref,*indices)
    a,b=map(len,indices)
    net=nn.Sequential(nn.Flatten(),nn.Linear(784,a),nn.ReLU(),nn.Linear(a,b),nn.ReLU(),nn.Linear(b,10)).eval()
    net.load_state_dict(torch.load(OUT/"modelo_compacto.pt",map_location="cpu",weights_only=True))
    for name,v in reduced.state_dict().items():
        assert torch.equal(v,net.state_dict()[name])
    x,y=inputs(repo.dataset("meta"),"cpu")
    acc=(net(x).argmax(1)==y).double().mean().item()*100
    row,=[r for r in exam["rows"] if (r["run"],r["dose"],r["method"])==(run,DOSES[k],"daño")]
    assert abs(row["accuracy"]-acc)<1e-8
    # Volver a jugar un mundo completo en un directorio efímero; el reloj no es determinista.
    import dosis_vivas as live
    world=(0,0,0)
    fname=live.world_id(world)+".json"
    recorded=json.loads((OUT/"mundos"/fname).read_text())
    gene=json.loads(live.GENES.read_text())["genes"]["0-0"]
    with TemporaryDirectory() as directory:
        live.OUT=Path(directory)
        (live.OUT/"mundos").mkdir()
        try:
            live.experiment((world,reg["salt"],recorded["stamp"],gene))
            replay=json.loads((live.OUT/"mundos"/fname).read_text())
        finally:
            live.OUT=OUT
    for arm in replay["arms"]:
        replay["arms"][arm].pop("seconds")
        recorded["arms"][arm].pop("seconds")
    assert replay==recorded
    manifest=OUT/"SHA256SUMS"
    files=sorted(p for p in HERE.rglob("*") if p.is_file() and p!=manifest
                 and "__pycache__" not in p.parts and p.suffix!=".tmp")
    expected="".join(f"{digest(p)}  {p.relative_to(HERE)}\n" for p in files)
    if sys.argv[1:]==["--sellar"]:
        manifest.write_text(expected)
    else:
        assert manifest.read_text()==expected
    print(f"Verificados {len(files)} archivos, 64 mundos, réplica determinista y checkpoint compacto en CPU.")

if __name__=="__main__":
    verify()
