from collections import Counter

import numpy as np
import pytest
from base72 import digest, load_json, sha
from birth80 import MARGIN, RATE, decode
from diseno_r3 import ARMS, CANDIDATES, CONFIRM, SHAM, Trial, genomes, trials
from analisis_r3 import AREA, RET, TERMINAL, choose, estimate, hits, pick, primary
from mecanismos_r3 import rate_probe, margin_probe
from simulacion_r3 import METRICS, execute


def test_interviene_un_solo_locus():
    gs=genomes()
    assert len(set(g.genome_hash for g in gs))==9 and len(gs)==11
    assert gs[0].genome_id!=gs[SHAM].genome_id and gs[SHAM].values==gs[0].values
    for a,g in zip(ARMS,gs,strict=True):
        idx=[j for j in range(64) if g.values[j]!=gs[0].values[j]]
        assert idx=={"tasa":[RATE],"margen":[MARGIN]}.get(a.gene,[])
        rules=decode(g)
        assert rules.rate==pytest.approx(.9*2**(a.dose if a.gene=="tasa" else 0))
        assert rules.margin==pytest.approx(20**(a.dose if a.gene=="margen" else 0))


def test_emparejamiento_y_paneles_disjuntos():
    all_blocks=set()
    for panel in ("desarrollo",*CONFIRM):
        cells=trials(panel)
        for c in cells:
            assert tuple(c.tasks()[i] for i in range(3)) in ((0,1,2),(1,0,2))
            assert c.tasks()==tuple((0,1,2,*c.tasks()[3:])[i] for i in c.streams())
        keys={c.birth() for c in cells}
        assert len(keys)==len(cells)//12 and keys.isdisjoint(all_blocks)
        all_blocks.update(keys)
    assert len(all_blocks)==60


def test_controles_fisicos():
    p=rate_probe()
    assert p["matched"]==96 and p["nonzero"]>0
    m=margin_probe()
    assert m["summary"]["arena_R2"]["inspected"]==60
    assert m["summary"]["flechas_8_0"]["inspected"]==5
    assert m["witnesses"]


def test_firma_cortes_y_neutralidad(tmp_path,monkeypatch):
    monkeypatch.setattr(Trial,"home",lambda self:tmp_path)
    c=Trial("prueba",0,0,0,0,1)
    path=execute((c,"test"))
    before=sha(path)
    summary=load_json(path)
    assert summary["rows"][0]["metrics"]==summary["rows"][SHAM]["metrics"]
    assert not any(summary["rows"][SHAM]["divergence"].values())
    prior=sha(tmp_path/"b3.recibo.json")
    (tmp_path/"b4.recibo.json").unlink()
    path.unlink()
    assert sha(execute((c,"test")))==before and sha(tmp_path/"b3.recibo.json")==prior
    with pytest.raises(ValueError,match="recibo incompatible"):
        execute((c,"otro"))


def test_eleccion_no_mira_los_extremos():
    x=np.zeros((12,len(ARMS),len(METRICS)))
    x[:,1,AREA]=30.
    x[:,2,AREA]=-2.
    x[:,3,AREA]=1.
    selected=choose(x)
    assert (selected["tasa"]["index"],selected["tasa"]["direction"])==(2,-1)
    assert selected["margen"]["direction"]==0
    assert hits([-1,0,1,2],1)==dict(n=4,ties=1,hits=2,accuracy=.625)
    assert hits([0,0],0)["accuracy"] is None
    assert estimate(np.ones(24))["ci"]==[1.,1.]


@pytest.mark.parametrize("direction",[-1,1])
def test_calibrador_distingue_dano_y_mejora(direction):
    x=np.zeros((24,12,len(ARMS),len(METRICS)))
    x[:,:,:,RET]=60
    x[:,:,0,AREA]=30
    x[:,:,2,AREA]=30+3*direction
    p=dict(cells=x,blocks=x.mean(1),counts=[Counter() for _ in ARMS],neutral=Counter())
    r=primary("tasa",dict(index=2,dose=-.5,dev_delta=2*direction,direction=direction),
              [p,p],dict(rate=dict(nonzero=1)))
    assert r["calibrator"] and r["improvement"]==(direction==1)
    assert r["budget"]["bloque"]["n"]==48 and r["budget"]["cuatro"]["n"]==12


def test_padres_comparten_suelo_y_desempates():
    x=np.zeros((len(ARMS),len(METRICS)))
    ids=list(CANDIDATES)
    x[:,RET]=60
    x[ids,AREA]=np.arange(9)
    x[ids,TERMINAL]=np.arange(9)[::-1]
    x[8,RET]=39
    assert pick(x,"curva",ids)[0]==[7,6]
    assert pick(x,"terminal",ids)[0]==[0,1]
