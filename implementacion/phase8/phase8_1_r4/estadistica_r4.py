"""Análisis registrado. La réplica evolutiva es el linaje y la de archivo es el mundo."""
import numpy as np
from scipy.stats import t

from base72 import load_json, sha
from diseno81 import commit
from diseno_r4 import ANCHORS, ARCH, FIELDS, LINES, METHODS, OUT, PANELS, SCREEN, SIZE, screen_world, worlds
from retorno_r4 import POLICIES, RETURN_FIELDS
from seleccion_r4 import record_path, scores_for
from vidas_r4 import validate_seal


def interval(values, alpha=.05):
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or not np.isfinite(v).all():
        raise ValueError("se requiere un vector finito de réplicas")
    if not len(v):
        return dict(n=0, mean=None, ci=None)
    mean = float(v.mean())
    if len(v) == 1:
        return dict(n=1, mean=mean, ci=None)
    half = float(t.ppf(1-alpha/2, len(v)-1) * v.std(ddof=1)/np.sqrt(len(v)))
    return dict(n=len(v), mean=mean, ci=[mean-half, mean+half])


def equal_panels(arrays, alpha):
    arrays = [np.asarray(x, dtype=float) for x in arrays]
    if min(map(len, arrays)) < 2:
        return dict(n=list(map(len, arrays)), mean=None, ci=None)
    mean = float(np.mean([x.mean() for x in arrays]))
    variances = np.array([x.var(ddof=1) / (4*len(x)) for x in arrays])
    if variances.sum() == 0:
        return dict(n=list(map(len, arrays)), mean=mean, ci=[mean, mean])
    df = variances.sum()**2 / sum(w*w/(len(x)-1) for w, x in zip(variances, arrays, strict=True))
    half = float(t.ppf(1-alpha/2, df) * np.sqrt(variances.sum()))
    return dict(n=list(map(len, arrays)), mean=mean, ci=[mean-half, mean+half])


def performance():
    sample = np.empty((len(PANELS), LINES, len(METHODS), 2, len(FIELDS)))
    anchors = np.empty((len(PANELS), LINES, len(ANCHORS), len(FIELDS)))
    matched = []
    pedigrees = {}
    for run in range(LINES):
        first, second = [load_json(record_path(run, gen)) for gen in (0, 1)]
        pair = first["matched"]
        if pair:
            initial = np.asarray(first["rules"]["curva"]["scores"])
            mr = dict(line=run, pair=pair, selection=(initial[pair[0]]-initial[pair[1]]).tolist(), exterior=[])
            matched.append(mr)
        pedigrees[str(run)] = {m:[first["rules"][m]["parents"], second["rules"][m]["parents"]] for m in METHODS}
        for panel_id, panel in enumerate(PANELS):
            summaries = [load_json(c.home()/"resumen.json") for c in worlds(panel, run)]
            anchors[panel_id, run] = scores_for(summaries, ["ref/"+a for a in ANCHORS])
            for j, method in enumerate(METHODS):
                for g, generation in enumerate((0, 2)):
                    raw = scores_for(summaries, [f"g{generation}/{method}/{i}" for i in range(SIZE)])
                    sample[panel_id, run, j, g] = raw.mean(axis=0)
                    if pair and method == "curva" and generation == 0:
                        mr["exterior"].append((raw[pair[0]]-raw[pair[1]]).tolist())
    neutral_equal = np.array_equal(anchors[:, :, 1], anchors[:, :, 4])
    plastic_gap = (anchors[:, :, 1, 0]-anchors[:, :, 3, 0]).mean(axis=1)
    reference_gap = (anchors[:, :, 0, 0]-anchors[:, :, 2, 0]).mean(axis=1)
    controls = bool(neutral_equal and min(plastic_gap) >= 20 and min(reference_gap) > 0)
    contrasts = {}
    gains = sample[:, :, :, 1]-sample[:, :, :, 0]
    for j, method in enumerate(METHODS[1:], start=1):
        x = gains[:, :, 0]-gains[:, :, j]
        absolute = sample[:, :, 0, 1]-sample[:, :, j, 1]
        area = interval(x[:, :, 0].mean(axis=0), .05/(len(METHODS)-1))
        retention = interval(absolute[:, :, 2].mean(axis=0), .10)
        checks = dict(magnitude=area["mean"] >= 2, interval=area["ci"][0] > 0, both=bool(min(x[:, :, 0].mean(1))>0),
                      retention=retention["ci"][0] > -2,
                      floor=bool(sample[:, :, 0, 1, 2].mean(1).min()>=40), controls=controls)
        contrasts[method] = dict(area=area, panels=x[:, :, 0].mean(1).tolist(), retention=retention,
                                 g2=interval(absolute[:, :, 0].mean(0)), checks=checks, passed=all(checks.values()),
                                 delta={k:interval(x[:, :, f].mean(0)) for f, k in enumerate(FIELDS)})
    stage_stats = {m:{f"g{g}":{k:interval(sample[:, :, j, i, f].mean(0)) for f, k in enumerate(FIELDS)}
                      for i, g in enumerate((0, 2))} for j, m in enumerate(METHODS)}
    key_fields = {k:interval([np.mean(np.asarray(obj["exterior"])[:, f]) for obj in matched])
                  for f, k in enumerate(FIELDS)}
    return dict(fields=FIELDS, stats=stage_stats, sample=sample.tolist(), anchors=anchors.tolist(),
                anchor_names=ANCHORS, plastic_gap=plastic_gap.tolist(), reference_gap=reference_gap.tolist(),
                neutral_equal=neutral_equal, controls=controls, comparisons=contrasts,
                overall=all(s["passed"] for s in contrasts.values()), matched=dict(rows=matched, stats=key_fields,
                enough=len(matched)>=8), pedigree=pedigrees)


def archive_effects():
    panels, contrast_data = {}, []
    for panel in ARCH:
        rows = [load_json(screen_world(panel, i).home()/"resumen.json") for i in range(SCREEN)]
        eligible = [r for r in rows if r["eligible"]]
        arr = np.asarray([[r["metrics"][p] for p in POLICIES] for r in eligible], dtype=float)
        arr = arr.reshape(len(eligible), len(POLICIES), len(RETURN_FIELDS))
        assert np.array_equal(arr[:, 0], arr[:, 3]) and (arr[:, 2, -2] == 0).all()
        info = [dict(world=r["world"], order=r["order"], exposure=r["archive_exposure"]) for r in eligible]
        relevant = sum(r["archive_exposure"][str(r["order"][3])] > 0 for r in eligible)
        panels[panel] = dict(eligible=len(eligible), screened=len(rows), rows=info, raw=arr.tolist(),
                             exposed_first=relevant, means=(arr.mean(0).tolist() if len(arr) else None))
        contrast_data.append(arr)
    comp = {}
    for ref, j in (("normal", 0), ("apagado", 2)):
        scores = [arr[:, 1]-arr[:, j] for arr in contrast_data]
        area = equal_panels([x[:, 0] for x in scores], .05/2)
        by_panel = [interval(v[:, 0]) for v in scores]
        enough = min(area["n"]) >= 8
        benefit = bool(enough and area["mean"] >= 2. and area["ci"][0] > 0 and min(b["mean"] for b in by_panel) > 0)
        equivalence = bool(enough and area["ci"][0] > -2 and area["ci"][1] < 2)
        comp[ref] = dict(area=area, panels=by_panel, enough=enough, benefit=benefit, equivalence=equivalence,
                         secondary={k:equal_panels([x[:, f] for x in scores], .05) for f, k in enumerate(RETURN_FIELDS)})
    return dict(fields=RETURN_FIELDS, modes=POLICIES, panels=panels, comparisons=comp)


def analyse(registry, frozen):
    inputs = {p:validate_seal(p, frozen) for p in PANELS}
    inputs.update({p:validate_seal(p, registry) for p in ARCH})
    output = dict(registry=registry, frozen=frozen, inputs=inputs, evolution=performance(), archive=archive_effects())
    commit(OUT/"resultado.json", output)
    print("Análisis completado ·", [(m, round(x["area"]["mean"], 3)) for m, x in output["evolution"]["comparisons"].items()], flush=True)
