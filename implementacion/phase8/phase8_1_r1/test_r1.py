import numpy as np
import pytest

from banco_r1 import addressed_block, group, run_block, variant
from base72 import digest, sha
from birth80 import nacer
from diseno81 import BANKS, RUNS, SIZE, commit
from diseno_r1 import MAPS, STAGES, canonical, chronological, stream_indices, subjects
from fiabilidad_r1 import ELIGIBLE, RECIPES, allocations, choose, evaluate_recipe, qualify, ranking, rho
from vida81 import block_run


def test_direcciones_y_retornos():
    names, seeds = set(), set()
    for stage in STAGES:
        for p in (0,1):
            for r in RUNS:
                for bank in BANKS:
                    returns = []
                    for i in range(MAPS):
                        w = canonical(stage,p,r,i,bank)
                        assert w.panel not in names and w.birth_seed not in seeds
                        names.add(w.panel)
                        seeds.add(w.birth_seed)
                        returns.append(w.order[3])
                        for o in (0,1):
                            assert chronological(w,o).order == tuple(w.order[s] for s in stream_indices(o))
                    assert sorted(returns)==[0,0,1,1]
    assert len(names)==192


@pytest.mark.parametrize("bank",BANKS)
def test_motor_alineado_identico_y_examen_inicial_congelado(bank):
    w = canonical("prueba",0,0,0,bank)
    g = subjects(0)[0]
    first = block_run(w,variant(bank),0,[nacer(g,w.birth_seed)],[True])
    copy = addressed_block(w,0,0,[nacer(g,w.birth_seed)],[True])
    assert digest(first)==digest(copy)
    # La práctica del mismo B y todos sus exámenes son idénticos para el gemelo congelado
    # incluso si B se presenta en la primera posición de la vida.
    frozen = nacer(g,w.birth_seed)
    direct = block_run(w,variant(bank),1,[frozen],[False])
    moved = run_block(w,1,0,[nacer(g,w.birth_seed)],[False])
    assert moved["stream_block"]==1 and moved["block"]==0
    assert digest(direct["rows"])==digest(moved["rows"])
    assert frozen.member.age==0


def test_restauracion_del_curriculo_invertido(tmp_path):
    w = canonical("prueba",0,1,1,"flechas")
    genes = subjects(1)[:1]
    original = group(w,1,genes,[True],tmp_path,"ensayo")
    stable = sha(tmp_path/"b2.recibo.json")
    # Simula un último bloque escrito sin recibo después de una interrupción.
    (tmp_path/"b4.recibo.json").unlink()
    (tmp_path/"medidas.json").unlink()
    restored = group(w,1,genes,[True],tmp_path,"ensayo")
    assert digest(original)==digest(restored) and sha(tmp_path/"b2.recibo.json")==stable
    with pytest.raises(ValueError,match="cadena alterada"):
        group(w,1,genes,[True],tmp_path,"otro")


@pytest.mark.parametrize("recipe",RECIPES)
def test_presupuesto_y_equilibrio(recipe):
    plans = allocations(recipe,3)
    assert len(set(plans))==len(plans)
    for plan in plans:
        for bank in plan:
            assert len(set(bank))==len(bank)==RECIPES[recipe]//2
            if recipe in ELIGIBLE or recipe=="cruzado4":
                assert sum(o for _,o in bank)*2==len(bank)


def test_padres_y_referencia_exterior():
    data = np.zeros((2,2,4,2,SIZE,2))
    data[...,0] = np.arange(SIZE)
    data[...,1] = 80.
    data[...,7,1] = 0.
    ties = np.tile(np.arange(SIZE),(2,1))
    metrics, detail = evaluate_recipe(data,allocations("equilibrado4",0)[0],ties)
    assert metrics["rho"]==1 and metrics["padres"]==1 and detail["parents"]==[[6,5],[6,5]]
    assert metrics["ganancia"]==2.
    assert rho(np.ones(8),np.arange(8))==0
    assert rho([1,1,2],[2,2,1])==pytest.approx(-1)
    assert ranking(np.ones(8),np.full((2,8),90.),np.arange(7,-1,-1))[0]==list(range(7,-1,-1))


def test_decision_y_presupuesto_comprometido():
    positive = dict(rho=dict(mean=.50,ci=[.01,.99]),delta=dict(mean=.10),
                    padres=dict(mean=.5),ganancia=dict(mean=.01))
    assert all(qualify(positive).values())
    assert not qualify({**positive,"ganancia":dict(mean=0.)})["utilidad"]
    assert not qualify({**positive,"rho":dict(mean=.50,ci=[0.,1.])})["intervalo"]
    rows = {r:positive for r in ELIGIBLE}
    assert choose(rows)==("equilibrado4",True)
    assert choose({r:{**positive,"delta":dict(mean=.09)} for r in rows})==("cruzado16",False)


@pytest.mark.parametrize("admitted",(False,True))
def test_competicion_solo_si_la_regla_firmada_lo_permite(tmp_path,monkeypatch,admitted):
    import competicion_r1 as experiment
    monkeypatch.setattr(experiment,"OUT",tmp_path)
    monkeypatch.setattr(experiment,"ROOT",tmp_path/"competicion")
    recipe = "equilibrado4"
    stats = dict(rho=dict(mean=.54,ci=[.1,.98]),delta=dict(mean=.14),
                 padres=dict(mean=.5 if admitted else .4),ganancia=dict(mean=.2))
    choice = commit(tmp_path/"eleccion.json",dict(recipe=recipe))
    evidence = commit(tmp_path/"confirmacion_resultado.json",dict(cohorts={"3":dict(recipes={recipe:stats})}))
    commit(tmp_path/"decision.json",dict(recipe=recipe,chosen=choice,confirmation=evidence,
                                        repeat_evolution=admitted,checks=qualify(stats)))
    if admitted:
        selected,stamp = experiment.registration()
        assert selected==recipe and stamp==sha(tmp_path/"competicion/registro.json")
        for r in RUNS:
            for gen in range(4):
                plan = experiment.plan_for(recipe,r,gen)
                assert plan in allocations(recipe,r) and sum(map(len,plan))==4
    else:
        with pytest.raises(ValueError,match="cierra la competición"):
            experiment.compete(1)
        assert not (tmp_path/"competicion").exists()


def test_encadenado_condicional_con_puntuaciones_sinteticas(tmp_path,monkeypatch):
    from base72 import load_json
    import competicion_r1 as experiment
    monkeypatch.setattr(experiment,"ROOT",tmp_path)

    def fixed_scores(stage,panel,run,plan,genes,home,stamp):
        assert sum(map(len,plan))==4 and len(genes)==SIZE
        rows = [dict(auc=float(j),terminal=float(SIZE-j),retention=75.) for j in range(SIZE)]
        return {b:dict(entries=rows) for b in BANKS},{}

    monkeypatch.setattr(experiment,"measure",fixed_scores)
    for arm,expected in (("curva",[7,6]),("terminal",[0,1])):
        files = experiment.evolve_lineage((2,arm,"equilibrado4","sintetico"))
        assert len(files)==5
        for generation,path in enumerate(files[:-1]):
            x = load_json(path)
            assert x["parents"]==expected and x["generation"]==generation
            if generation:
                assert x["previous"]==sha(files[generation-1])
        result = load_json(experiment.exterior_unit((2,arm,3,0,"linajes-de-prueba")))
        assert result["population"]==3.5 and result["champion"]==expected[0]
