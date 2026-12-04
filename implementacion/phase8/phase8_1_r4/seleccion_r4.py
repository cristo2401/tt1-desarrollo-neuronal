"""Selección ciega al exterior y transmisión desde progenitores maduros."""
import numpy as np
from base72 import load_json, sha
from birth80 import descendiente
from design_r2 import read_group
from diseno81 import alleles, commit
from diseno_r4 import (ANCHORS, LINES, METHODS, OUT, PANELS, SIZE, TypedGenome, base, initial,
                       key, matched_pair, mature_as, offspring, select, worlds)
from vidas_r4 import parallel, seal, simulate, validate_seal


def record_path(run, generation):
    return OUT/"linajes"/f"l{run:03d}"/f"g{generation}.json"


def cohort(run, generation):
    if generation == 0:
        return {m:initial(run, m) for m in METHODS}
    data = load_json(record_path(run, generation-1))
    return {m:[TypedGenome.from_dict(g) for g in data["rules"][m]["descendencia"]] for m in METHODS}


def candidate_roster(populations):
    return [(f"{m}/{i}", g, True) for m, group in populations.items() for i, g in enumerate(group)]


def anchor_roster(run):
    ancestor = base(run)
    return [("ref/"+label, alleles(ancestor, raw, 0., f"{ancestor.genome_id}/ref/{label}", 1, "REFERENCIA"),
             label != "congelado") for label, raw in zip(ANCHORS, (-1., 0., 1., 0., 0.), strict=True)]


def scores_for(summaries, tags):
    return np.mean([[s["metrics"][s["index"][tag]] for tag in tags] for s in summaries], axis=0)


def pick_generation(stage, run, generation, source):
    cells = worlds(stage, run)
    reports = [load_json(c.home()/"resumen.json") for c in cells]
    populations = cohort(run, generation)
    first = read_group(cells[0].home()/"b4.json.gz")
    rules, pair = {}, None
    for method in METHODS:
        tags = [f"{method}/{i}" for i in range(SIZE)]
        scores = scores_for(reports, tags)
        genomes = populations[method]
        ranking, parents = select(method, scores, genomes, run, generation)
        mature = [mature_as(first["rows"][reports[0]["index"][tags[i]]]["checkpoint"], genomes[i]) for i in parents]
        children, family = offspring(mature, run, method, generation+1)
        rules[method] = dict(population=[g.to_dict() for g in genomes], scores=scores.tolist(), ranking=ranking,
                             parents=parents, descendencia=[g.to_dict() for g in children], family=family)
        if generation == 0 and method == "curva":
            pair = matched_pair(scores, run)
    path = record_path(run, generation)
    prev = None if generation == 0 else sha(record_path(run, generation-1))
    commit(path, dict(line=run, generation=generation, source=source, previous=prev, rules=rules,
                      matched=pair, mature_source=sha(cells[0].home()/"b4.json.gz")))
    return path


def selection(registry, workers):
    source = registry
    for generation in (0, 1):
        stage = f"seleccion_g{generation}"
        jobs = []
        for run in range(LINES):
            roster = candidate_roster(cohort(run, generation))
            jobs.extend((c, roster, source) for c in worlds(stage, run))
        files = parallel(simulate, jobs, workers, stage)
        parent = seal(stage, source, files)
        plans = [pick_generation(stage, r, generation, parent) for r in range(LINES)]
        source = seal(f"padres_g{generation}", parent, plans)
    return source


def frozen_selection(registry):
    source = registry
    for g in (0, 1):
        source = validate_seal(f"seleccion_g{g}", source)
        source = validate_seal(f"padres_g{g}", source)
    return source


def exterior_roster(run):
    roster = []
    home = worlds("seleccion_g0", run)[0].home()
    index = load_json(home/"resumen.json")["index"]
    mature_rows = read_group(home/"b4.json.gz")["rows"]
    for gen in (0, 2):
        populations = cohort(run, gen)
        for tag, gene, plastic in candidate_roster(populations):
            if gen == 0:
                parent = mature_as(mature_rows[index[tag]]["checkpoint"], gene)
                child = descendiente(parent, key("transmision_exterior_g0", run, tag))
                assert child.genome.parent_ids == (gene.genome_id,) and child.genome.genome_hash == gene.genome_hash
                assert parent.member.age == 480 and child.member.age == 0 and not child.cards.rows
                gene = child.genome
            roster.append((f"g{gen}/{tag}", gene, plastic))
    return roster + anchor_roster(run)


def exterior(source, workers):
    for stage in PANELS:
        jobs = []
        for run in range(LINES):
            roster = exterior_roster(run)
            jobs.extend((c, roster, source) for c in worlds(stage, run))
        files = parallel(simulate, jobs, workers, stage)
        seal(stage, source, files)
