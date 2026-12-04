"""Lectura prospectiva por linaje y auditoría de cambios dentro de cada gemelo."""
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import t
from estudio import ARMS, ORDER
from relevo85 import BLOCK

START=8*BLOCK
END_SECOND=3*BLOCK
N=480
NAMES={"rama":"Rama por desuso","conservar":"Conservar todo","desuso":"Patrones por desuso",
       "atribucion":"Patrones por consecuencias","pareado":"Patrones al azar, igual dosis"}


def paired_ci(values):
    x=np.array(values)
    width=t.isf(.05/(2*3),15)*x.std(ddof=1)/4
    return dict(mean=float(x.mean()),ci=[float(x.mean()-width),float(x.mean()+width)],
                lineage=x.tolist(),panel=[float(x[:8].mean()),float(x[8:].mean())])


def pattern_events(row):
    return [(ev["age"],*op) for ev in row["events"] for op in ev["ops"] if len(op)==3]


def analyse(worlds):
    rows=defaultdict(list)
    counts={a:Counter() for a in ARMS}
    impact=defaultdict(list)
    total_veto=Counter()
    raw=[]
    different=total=exposed=targeted=0
    for w in worlds:
        g=w["arms"]
        ref=g["conservar"]["exams"][END_SECOND//4][0]
        a=pattern_events(g["atribucion"])
        r=pattern_events(g["pareado"])
        assert [x[:3] for x in a]==[x[:3] for x in r]
        assert g["atribucion"]["logical_sum"]==g["pareado"]["logical_sum"]
        assert g["atribucion"]["rehab"]==g["pareado"]["rehab"]
        exposed+=int(any(e[0]<=START for e in a))
        targeted+=int(any(END_SECOND<age<=START and src in g["atribucion"]["routes_exit_a"]
                          for age,op,src,ix in a if op in ("atenua","borra")))
        for x,y in zip(a,r,strict=True):
            if x[1]=="atenua":
                total+=1
                different+=int(x[3]!=y[3])
        total_veto.update(g["atribucion"]["extra"]["veto"])
        for name,rec in g.items():
            xs=np.asarray(rec["exams"])
            assert xs.shape==(121,3) and np.all(np.isfinite(xs)) and np.all((0<=xs)&(xs<=100))
            assert rec["terminal"]["child"]["phenotype"]["member"]["age"]==480
            assert rec["terminal"]["germ"]["genome_hash"]==w["gene"]
            assert rec["allocated_sum"]>=rec["logical_sum"]>0
            timing=found=None
            if ref>=70:
                reach=np.flatnonzero(xs[START//4:(START+BLOCK)//4+1,0]>=ref-5)
                found=bool(len(reach))
                timing=4*int(reach[0]) if found else BLOCK
            area=np.mean([np.trapezoid(xs[b*12:b*12+13,task],dx=1/12) for b,task in enumerate(ORDER)])
            vals=dict(exit=float(xs[END_SECOND//4,0]),arrival=float(xs[START//4,0]),
                      area=float(area),logical=rec["logical_sum"]/N,allocated=rec["allocated_sum"]/N,
                      recover=timing,hit=found)
            rows[name].append((w["p"],vals))
            raw.append(dict(p=w["p"],side=w["side"],v=w["variant"],arm=name,**vals))
            counts[name]["rehabilitados"]+=sum(e[2] for e in rec["rehab"])
            for ev in rec["events"]:
                for op in ev["ops"]:
                    counts[name][op[0]]+=1
                    if ev.get("weights"):
                        before,after=np.asarray(ev["weights"])
                        factor={"atenua":.5,"borra":0.,"restaura":2.}[op[0]]
                        np.testing.assert_array_equal(before*factor,after)
                if len(ev["ops"])==1:
                    impact[(name,ev["ops"][0][0])].append(float(np.mean(np.subtract(ev["post"],ev["pre"]))))
    assert all(len(rs)==64 for rs in rows.values())
    means={}
    units={}
    for name,d in rows.items():
        units[name]=[np.mean([v["arrival"] for j,v in d if j==p]) for p in range(16)]
        stats={field:float(np.mean([v[field] for _,v in d])) for field in ("arrival","exit","area","logical","allocated")}
        eligible=[v for _,v in d if v["recover"] is not None]
        stats.update(eligible=len(eligible),recover=float(np.mean([v["recover"] for v in eligible])) if eligible else None,
                     hit=sum(v["hit"] for v in eligible))
        means[name]=stats
    effects={k:paired_ci(np.subtract(units["atribucion"],units[k])) for k in ("rama","pareado","conservar")}
    return dict(worlds=64,lives=320,matches=153600,targeted=targeted,exposed=exposed,different=different,n_doses=total,
                means=means,contrasts=effects,raw=raw,events={k:dict(v) for k,v in counts.items()},
                effects_immediate={f"{k[0]}-{k[1]}":dict(n=len(v),mean=float(np.mean(v))) for k,v in impact.items()},
                vetos=dict(total_veto))


def fmt(x):
    return "s/d" if x is None else f"{x:.2f}".replace(".",",")


def write_report(r,path):
    lines=["# 8.5-R1 · Qué se conserva tras 240 partidas de ausencia","",
           "Se evaluaron 320 hijos con nacimiento limpio en 64 mundos y 16 genealogías. Cada vida recorrió 480 partidas. El examen de regreso mide la probabilidad de responder correctamente en A antes de volver a practicar.","",
           "| Gemelo | A al salir | A al volver | Área de aprendizaje | Partidas para recuperar¹ | Recuperan | Coeficientes lógicos medios |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        d=r["means"][a]
        lines.append(f"| {NAMES[a]} | {fmt(d['exit'])} | {fmt(d['arrival'])} | {fmt(d['area'])} | {fmt(d['recover'])} | {d['hit']}/{d['eligible']} | {fmt(d['logical'])} |")
    lines+=["","¹ Se usa como referencia el acierto de salida del conservador menos cinco puntos. Entran los mismos mundos para todos los gemelos, con referencia de salida de al menos 70 %. El examen se repite cada cuatro partidas, con tiempo máximo de 48 incluso para quienes agotan el presupuesto.","",
            "## Contrastes registrados","","Cada fila estima la diferencia de la poda por consecuencias frente al método indicado en el primer examen de regreso a A. Los IC simultáneos de 95 % agrupan por genealogía.","",
            "| Comparador | Diferencia | IC simultáneo | Dos paneles | Criterio registrado |","|---|---:|---:|---:|---|"]
    for a,d in r["contrasts"].items():
        lo,hi=d["ci"]
        ok=lo>-2 if a=="conservar" else (lo>0 and d["mean"]>=2 and (a!="pareado" or r["exposed"]>=32))
        label="Preservación" if a=="conservar" else "Superioridad"
        lines.append(f"| {NAMES[a]} | {fmt(d['mean'])} | {fmt(lo)} a {fmt(hi)} | {fmt(d['panel'][0])} / {fmt(d['panel'][1])} | {label} {'cumplida' if ok else 'pendiente'} |")
    lines+=["","## Qué se cambió en el cuerpo","","| Método | Ramas borradas | Atenuaciones | Pares de coeficientes borrados | Reversiones | Pares rehabilitados al volver a practicar |","|---|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        e=r["events"][a]
        lines.append("| "+" | ".join([NAMES[a],*[str(e.get(k,0)) for k in ("poda","atenua","borra","restaura","rehabilitados")]])+" |")
    lines+=["",f"En {r['exposed']}/64 mundos el controlador intervino antes del regreso largo. En {r['targeted']}/64 mundos atenuó o borró un patrón durante la ausencia larga en una rama que respondía a A al salir. El gemelo al azar eligió otra característica en {r['different']} de las {r['n_doses']} atenuaciones de la vida completa. Las edades, ramas, dosis, rehabilitaciones y cantidad de coeficientes lógicos coincidieron en cada pareja. Los vetos se cuentan por rama y revisión. Por riesgo hubo {r['vetos'].get('riesgo',0)} y por cobertura insuficiente {r['vetos'].get('cobertura',0)}.","",
            "| Intervención aislada | Casos | Cambio inmediato de acierto medio A/B/C |","|---|---:|---:|"]
    for a,k in (("rama","poda"),("atribucion","atenua"),("pareado","atenua"),("atribucion","borra"),("pareado","borra")):
        d=r["effects_immediate"].get(f"{a}-{k}")
        if d:
            lines.append(f"| {NAMES[a]} · {k} | {d['n']} | {fmt(d['mean'])} |")
    lines+=["","Los cambios inmediatos comparan exactamente los mismos pesos entrenados y entradas antes y después de una sola operación. Incluyen las tres tareas del juez. Las decisiones del organismo sólo ven sus propias señales, acciones y recompensas. El control de rama difiere tanto en granularidad como en el momento de intervención. El gemelo de igual dosis aísla la selección de la característica. Los seis patrones sensoriales se definieron por construcción. Los borrados fijan a cero dos valores de la matriz densa y suprimen su contribución hasta que la rama vuelve a entrenarse. El almacenamiento lógico excluye los recuerdos de atribución y las matrices densas siguen reservando los mismos bytes. Una medida de ahorro de RAM o generalización a modelos mayores requiere otro ensayo.","","[Protocolo](PROTOCOLO.md) · [Datos por mundo](artifacts/resultados.json) · [Auditoría y reproducción](artifacts/cierre.json)"]
    path.write_text("\n".join(lines)+"\n")
