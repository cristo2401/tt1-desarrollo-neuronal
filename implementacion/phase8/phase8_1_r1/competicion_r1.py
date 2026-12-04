"""Competición condicional del protocolo. La confirmación firmada autoriza la primera vida."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from analisis81 import paired
from banco_r1 import group
from base72 import load_json, sha
from diseno81 import ARMS, BANKS, GENERATIONS, RUNS, SIZE, commit, founder
from diseno_r1 import FLOORS, HERE, OUT, canonical, key
from evolucion81 import populate, rank_population
from fiabilidad_r1 import RECIPES, allocations, qualify
from neurodev_phase4.genome.representation import TypedGenome
from neurodev_phase4.lineage.genealogy import Genealogy

ROOT = OUT/"competicion"


def plan_for(recipe,run,generation):
    plans = allocations(recipe,run)
    return plans[key("rotacion-evolutiva",run,generation)%len(plans)]


def registration():
    choice = load_json(OUT/"eleccion.json")
    decision = load_json(OUT/"decision.json")
    confirm = load_json(OUT/"confirmacion_resultado.json")
    stats = confirm["cohorts"]["3"]["recipes"][choice["recipe"]]
    checks = qualify(stats)
    if (decision["recipe"]!=choice["recipe"] or decision["chosen"]!=sha(OUT/"eleccion.json")
            or decision["confirmation"]!=sha(OUT/"confirmacion_resultado.json") or decision["checks"]!=checks
            or not (decision["repeat_evolution"] and all(checks.values()))):
        raise ValueError("la confirmación firmada cierra la competición")
    recipe = choice["recipe"]
    plans = {f"{r}/{g}":plan_for(recipe,r,g) for r in RUNS for g in range(GENERATIONS)}
    stamp = commit(ROOT/"registro.json",dict(decision=sha(OUT/"decision.json"),code=sha(HERE/"competicion_r1.py"),
                   recipe=recipe,arms=list(ARMS),founders=[810100+r for r in RUNS],plans=plans,
                   exterior=dict(panels=2,maps_per_bank_and_panel=1,orders=[0,1],generations=[0,3])))
    return recipe,stamp


def measure(stage,panel,r,plan,genes,home,stamp):
    per_bank = {}
    signatures = {}
    for bank,allocation in zip(BANKS,plan,strict=True):
        results = []
        for rep,order in allocation:
            path = home/bank/f"m{rep}"/f"o{order}"
            stats = group(canonical(stage,panel,r,rep,bank),order,genes,[True]*len(genes),path,stamp)
            results.append(stats["entries"])
            signatures[str(path.relative_to(ROOT))] = sha(path/"medidas.json")
        per_bank[bank] = dict(entries=[{metric:float(np.mean([x[j][metric] for x in results]))
                              for metric in ("auc","terminal","retention")} for j in range(len(genes))])
    return per_bank,signatures


def evolve_lineage(job):
    r,arm,recipe,stamp = job
    home = ROOT/"seleccion"/f"r{r}"/arm
    lineage = 810100+r
    pedigree = Genealogy()
    pedigree.register(founder(lineage),arm)
    prev, previous_sha = None,None
    files = []
    for gen in range(GENERATIONS):
        genes,mutations = populate(lineage,arm,gen,prev)
        for individual in genes:
            pedigree.register(individual,arm)
        banks,links = measure("evolucion",gen,r,plan_for(recipe,r,gen),genes,home/f"g{gen}",stamp)
        metrics,ranking = rank_population(lineage,gen,arm,banks,FLOORS)
        prev = dict(run=r,lineage=lineage,arm=arm,generation=gen,registry=stamp,previous=previous_sha,
                    genomes=[g.to_dict() for g in genes],mutations=mutations,banks=banks,measurements=links,
                    metrics=metrics,ranking=ranking,parents=ranking[:2])
        path = home/f"g{gen}.json"
        previous_sha = commit(path,prev)
        files.append(path)
    path = home/"genealogia.json"
    commit(path,dict(last=previous_sha,pedigree=pedigree.state_dict()))
    return files+[path]


def exterior_unit(job):
    r,arm,gen,panel,stamp = job
    source = ROOT/"seleccion"/f"r{r}"/arm/f"g{gen}.json"
    home = ROOT/"exterior"/f"r{r}"/arm/f"g{gen}"/f"p{panel}"
    record = load_json(source)
    genes = [TypedGenome.from_dict(g) for g in record["genomes"]]
    plan = (((0,0),(0,1)),)*len(BANKS)
    banks,links = measure("exterior",panel,r,plan,genes,home,stamp)
    scores = np.mean([[row["auc"] for row in banks[b]["entries"]] for b in BANKS],axis=0)
    path = home/"poblacion.json"
    commit(path,dict(genealogy=sha(source),registry=stamp,measurements=links,auc=scores.tolist(),
                     population=float(scores.mean()),champion=float(scores[record["ranking"][0]])))
    return path


def compete(workers):
    recipe,stamp = registration()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        lists = pool.map(evolve_lineage,product(RUNS,ARMS,[recipe],[stamp]))
        files = {str(p.relative_to(ROOT)):sha(p) for paths in lists for p in paths}
        frozen = commit(ROOT/"linajes_sellados.json",dict(registry=stamp,files=files))
        for name,value in files.items():
            if sha(ROOT/name)!=value:
                raise ValueError("genealogía alterada antes de la evaluación exterior")
        evaluations = list(pool.map(exterior_unit,product(RUNS,ARMS,(0,3),(0,1),[frozen])))
    fresh = commit(ROOT/"exterior_sellado.json",dict(lineages=frozen,files={str(p.relative_to(ROOT)):sha(p) for p in evaluations}))
    changes = {}
    for arm in ARMS:
        changes[arm] = {}
        for role in ("population","champion"):
            values = []
            for r in RUNS:
                home = ROOT/"exterior"/f"r{r}"/arm
                values.append(float(np.mean([load_json(home/"g3"/f"p{p}"/"poblacion.json")[role]-
                    load_json(home/"g0"/f"p{p}"/"poblacion.json")[role] for p in (0,1)])))
            changes[arm][role] = paired(values)
    contrasts = {arm:paired(np.subtract(changes["curva"]["population"]["runs"],changes[arm]["population"]["runs"]))
                 for arm in ARMS[1:]}
    primary = contrasts["terminal"]
    result = dict(frozen=fresh,changes=changes,contrasts=contrasts,primary_met=primary["mean"]>=2
                  and primary["ci"][0]>0 and min(primary["panels"])>0,
                  selection_lives_per_arm=SIZE*GENERATIONS*len(RUNS)*RECIPES[recipe],
                  exterior_lives_per_arm=SIZE*2*len(RUNS)*2*len(BANKS)*2)
    commit(ROOT/"resultado.json",result)
