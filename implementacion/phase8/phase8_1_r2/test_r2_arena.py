from dataclasses import replace

import numpy as np
import pytest

from banks80 import grid_inputs
from base72 import digest
from birth80 import nacer
from diseno81 import CUTS, SIZE, World
from diseno_arena import Cell, genes, practice_tickets
from efectos_arena import GLOBAL, detectable_multiplier, resolution, sources
from medidas_arena import FEATURES, features, independent_panels, residual, select
from simular_arena import run_block, stimuli
from vida81 import block_run


def test_tickets_de_mapa_y_acciones():
    c = Cell("prueba",0,0,0,0,0)
    def tape(world,component):
        return practice_tickets(world.space("mapa",world.layout),world.space("accion",world.action),0,0,component)
    for kind in ("juego","observacion"):
        base = tape(c,kind)
        assert all(x.seat==y.seat and x.world!=y.world and (x.actor,x.rival)==(y.actor,y.rival)
                   for x,y in zip(base,tape(replace(c,layout=1),kind),strict=True))
        assert all(x.world==y.world and x.actor!=y.actor and x.rival!=y.rival
                   for x,y in zip(base,tape(replace(c,action=1),kind),strict=True))
        assert c.birth(0)!=c.birth(1) and c.birth(0)==replace(c,layout=1,action=1,order=1).birth(0)


def test_paridad_simulador_y_doble_examen(monkeypatch):
    name = "8.1-R2/prueba/paridad"
    c = Cell("prueba",0,0,0,0,0)
    monkeypatch.setattr(Cell,"space",lambda self,role,k:name if role!="examen" or k==0 else name+"/segunda-lectura")
    g = genes(0)[0]
    w = World(name,0,"morpho",c.tasks(),17)
    group = [nacer(g,17),nacer(g,17)]
    original = block_run(w,"original",0,group,[True,False])
    twins = [nacer(g,17),nacer(g,17)]
    current = run_block(c,0,twins,[True,False])
    native,cues = grid_inputs(name,0,0,-1,0,True)
    batch,found,_ = stimuli(name,name,0,0)
    assert tuple(native)==batch and np.array_equal(cues,found)
    for a,b in zip(original["rows"],current["rows"],strict=True):
        assert a["end"]==b["end"] and a["practice_sha"]==b["practice"] and a["events"]==b["events"]
        for old,new in zip(a["exams"],b["exams"][0],strict=True):
            assert old["margins"]==new["margins"] and old["sha"]==new["action_sha"]
        assert b["exams"][0]!=b["exams"][1]
    assert digest(twins[1].sealed())==digest(nacer(g,17).sealed())


@pytest.mark.parametrize("order",[(0,1,2,1,0),(1,0,2,0,1)])
def test_pesos_y_visitas(order):
    curves = np.array([np.full(len(CUTS),10*(t+1)+(5 if i>2 else 0)) for i,t in enumerate(order)])
    row = features(curves,order,71.)
    assert np.allclose(row[:3],[12.5,22.5,30])
    assert np.allclose(row[3:8],[10,20,30,15,25])
    assert np.isclose(row[GLOBAL],curves.mean()) and row[-1]==71.


def test_perfiles_asignados_sin_oraculo_del_examen():
    t = np.zeros((SIZE,len(FEATURES)))
    t[:,:3]=[[99,0,50],[0,98,50],[55,55,55],[54,54,54],*[([10]*3)]*4]
    t[:,GLOBAL] = t[:,:3]@[.4,.4,.2]
    t[:,-1]=70
    t[:,FEATURES.index("igual")]=t[:,:3].mean(1)
    ties=np.arange(SIZE)
    parents,assigned=select(t,"perfil",ties)
    assert parents==[0,1] and assigned==[0,1,0]
    held=t.copy()
    held[:2,:3]=held[:2,:3][::-1]
    metrics,details=independent_panels(t,held,[ties,ties])
    assert details["perfil"]["assignments"][0]==[0,1,0]
    assert details["perfil"]["held_scores"][0]==pytest.approx(50/3)
    t[0,-1]=0
    assert 0 not in select(t,"perfil",ties)[0]
    assert np.allclose(residual(t[:,:3]).mean(0),0)


def test_factor_plantado_y_unidades_de_resolucion():
    x=np.zeros((2,2,2,2,2,2,SIZE,len(FEATURES)))
    x[:,1,...,GLOBAL]=np.arange(SIZE)
    z=sources(x)
    assert z["fraccion_mapa"]==pytest.approx(1) and z["mapa_relativo"]>0
    assert z["acciones_relativo"]==z["nacimiento_relativo"]==z["examen_relativo"]==0
    assert detectable_multiplier(4)>detectable_multiplier(8)>0
    blocks=np.broadcast_to(np.arange(SIZE)[None,:,None],(8,SIZE,len(FEATURES)))
    m,d=resolution(blocks,[blocks[0],blocks[0]])
    assert m["mde4"]==0 and sum(bin["same"] for bin in d["bins"])==56


@pytest.mark.parametrize("blocks",[4,8])
def test_potencia_bilateral_por_integracion_independiente(blocks):
    from scipy.integrate import quad
    from scipy.stats import chi2, norm, t
    df = blocks-1
    lam = detectable_multiplier(blocks)*np.sqrt(blocks)
    critical = t.ppf(.975,df)
    def conditional(v):
        cutoff = critical*np.sqrt(v/df)
        return (norm.sf(cutoff-lam)+norm.cdf(-cutoff-lam))*chi2.pdf(v,df)
    assert quad(conditional,0,np.inf)[0]==pytest.approx(.8,abs=1e-9)


def test_reanudacion_de_lote_y_contrato(tmp_path,monkeypatch):
    import simular_arena
    from base72 import sha
    c=Cell("prueba",0,0,1,1,1)
    g=genes(0)[0]
    monkeypatch.setattr(Cell,"home",lambda self:tmp_path)
    monkeypatch.setattr(simular_arena,"roster",lambda cell:[(g,17,True),(g,17,False)])
    summary=simular_arena.group((c,"ensayo"))
    final_sha=sha(summary)
    skip_sha=sha(tmp_path/"b3.recibo.json")
    (tmp_path/"b4.recibo.json").unlink()
    summary.unlink()
    assert sha(simular_arena.group((c,"ensayo")))==final_sha
    assert sha(tmp_path/"b3.recibo.json")==skip_sha
    with pytest.raises(ValueError,match="cadena alterada"):
        simular_arena.group((c,"distinto"))
