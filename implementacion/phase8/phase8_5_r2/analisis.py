"""Inferencia emparejada sobre las 16 genealogías y controles internos."""
from collections import Counter
import numpy as np
from scipy.stats import t
from vidas import ARMS, BLOCK, EXIT, GAPS

NAMES = {"atribucion":"Poda por daño", "conservar":"Conservar todo", "rama":"Rama por desuso",
         "pareado":"Patrones al azar, igual dosis"}


def assess(worlds):
    assert len(worlds)==64 and len({tuple(w["world"]) for w in worlds})==64
    metrics = []
    exposures = Counter()
    primary = {}
    summary = {}
    for w in worlds:
        histories = w["lives"]
        assert [v["gap"] for v in histories] == list(GAPS)
        longest = histories[-1]["arms"]
        origin = longest["conservar"]["exams"][EXIT//4][0]
        for life in histories:
            gap = life["gap"]
            ret = EXIT + gap
            end = ret + BLOCK
            lead = life["arms"]["atribucion"]
            yoked = life["arms"]["pareado"]
            def doses(rec):
                return [e[:3] for e in rec["events"] if e[1] in ("atenua","restaura","borra")]
            assert doses(lead) == doses(yoked) and lead["logical_sum"] == yoked["logical_sum"]
            exposures[gap] += int(any(e[0]<=ret for e in doses(lead)))
            for arm, r in life["arms"].items():
                exams = np.asarray(r["exams"])
                assert exams.shape == (end//4+1,3) and np.all(np.isfinite(exams))
                assert np.all((exams>=0)&(exams<=100))
                np.testing.assert_allclose(exams[0],25.,rtol=0,atol=1e-12)
                np.testing.assert_array_equal(exams[:ret//4+1],longest[arm]["exams"][:ret//4+1])
                assert all(h == longest[arm]["prefix"][age] for age,h in r["prefix"].items())
                y = exams[ret//4:,0]
                reaches = np.flatnonzero(y >= origin-5)
                count = Counter(e[1] for e in r["events"] if e[0] <= ret)
                metrics.append(dict(world=w["world"], arm=arm, gap=gap, arrival=float(y[0]),
                    exit=float(exams[EXIT//4,0]), final=exams[-1].tolist(), eligible=origin>=70,
                    time=int(4*reaches[0]) if len(reaches) else BLOCK, hit=bool(len(reaches)),
                    logical=r["logical_sum"]/end,allocated=r["allocated_sum"]/end, operations=dict(count)))
    for gap in GAPS:
        arms={}
        for arm in ARMS:
            rows=[r for r in metrics if r["gap"]==gap and r["arm"]==arm]
            eligible=[r for r in rows if r["eligible"]]
            counts=Counter()
            for r in rows:
                counts.update(r["operations"])
            arms[arm]=dict(arrival=float(np.mean([r["arrival"] for r in rows])),
                exit=float(np.mean([r["exit"] for r in rows])), final=np.mean([r["final"] for r in rows], axis=0).tolist(),
                time=float(np.mean([r["time"] for r in eligible])) if eligible else None,
                eligible=len(eligible),recovered=sum(r["hit"] for r in eligible),
                logical=float(np.mean([r["logical"] for r in rows])),
                allocated=float(np.mean([r["allocated"] for r in rows])),events=dict(counts))
        summary[str(gap)]=arms
    for ctrl in ("rama","pareado","conservar"):
        paired=[]
        for p in range(16):
            def by_gene(arm):
                return [r["arrival"] for r in metrics if r["world"][0]==p and r["gap"]==max(GAPS) and r["arm"]==arm]
            one, other = by_gene("atribucion"), by_gene(ctrl)
            assert len(one) == len(other) == 4
            paired.append(float(np.mean(np.subtract(one,other))))
        mean=float(np.mean(paired))
        width=float(t.isf(.05/6,15)*np.std(paired,ddof=1)/4)
        lower=mean-width
        passed=(lower > -2 if ctrl=="conservar" else
                lower>0 and mean>=2 and (ctrl!="pareado" or exposures[max(GAPS)]>=32))
        primary[ctrl]=dict(mean=mean,ci=[lower,mean+width],units=paired,
                           panels=[float(np.mean(v)) for v in np.array_split(paired,2)],passed=bool(passed))
    return dict(summary=summary,primary=primary,exposure={str(k):int(v) for k,v in exposures.items()},
                worlds=64,trajectories=len(metrics),interactions=sum(EXIT+r["gap"]+BLOCK for r in metrics),
                metrics=metrics)


def figure(worlds, path):
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(1,2,figsize=(10,4.3),layout="constrained",width_ratios=(1.65,1),sharey=True)
    styles={"conservar":("#334155","--"),"rama":("#ad4050","-"),"pareado":("#917147","-."),
            "atribucion":("#08796b","-")}
    for arm,(color,style) in styles.items():
        a=np.mean([np.asarray(w["lives"][-1]["arms"][arm]["exams"])[:,0] for w in worlds],axis=0)
        k=EXIT//4
        n=max(GAPS)//4
        axes[0].plot(np.arange(n+1)*4,a[k:k+n+1],style,color=color,label=NAMES[arm],linewidth=1.8)
        axes[1].plot(np.arange(BLOCK//4+1)*4,a[k+n:],style,color=color,linewidth=1.8)
    axes[0].set(title="Mientras aprende B y C",xlabel="Partidas desde que dejó A",ylabel="Acierto en A (%)",
                xticks=[0,240,480,720])
    axes[1].set(title="Al volver a practicar A",xlabel="Partidas desde el regreso",xticks=[0,16,32,48])
    for ax in axes:
        ax.set_ylim(0,100)
        ax.grid(axis="y",alpha=.2)
    axes[0].legend(loc="lower left",fontsize=8,ncols=2,frameon=False)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def write_report(result, checks, path):
    def f(x):
        return "s/d" if x is None else f"{x:.2f}".replace(".",",")
    table=result["summary"]
    rows=["# 8.5-R2 · Seguimiento de vidas largas",
          "",f"Se completaron {result['worlds']} mundos inéditos, 16 genealogías y {result['trajectories']} trayectorias emparejadas. Se ejecutaron {result['interactions']:,} partidas de entrenamiento principal. Los tres calendarios reproducen el mismo nacimiento por mundo y método. Los prefijos comunes se repitieron y verificaron en todos los brazos. Las repeticiones técnicas para reanudación se contabilizan aparte.".replace(f"{result['interactions']:,}",f"{result['interactions']:,}".replace(",",".")),
          "","## Acierto al recuperar el acceso a A","","| Método | A al salir | 48 partidas fuera | 240 fuera | 720 fuera |","|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        vals=[table["720"][arm]["exit"],*[table[str(k)][arm]["arrival"] for k in GAPS]]
        rows.append("| "+" | ".join([NAMES[arm],*map(f,vals)])+" |")
    rows+=["","![Retención y recuperación de A](artifacts/retencion.png)","",
           "## Contrastes registrados al cabo de 720 partidas","","| Poda por daño frente a | Diferencia en puntos | IC simultáneo 95 % | Dos paneles | Criterio |","|---|---:|---:|---:|---|"]
    for arm,d in result["primary"].items():
        criterion="Preservación" if arm=="conservar" else "Superioridad"
        rows.append(f"| {NAMES[arm]} | {f(d['mean'])} | {f(d['ci'][0])} a {f(d['ci'][1])} | {f(d['panels'][0])} / {f(d['panels'][1])} | {criterion} {'cumplida' if d['passed'] else 'pendiente'} |")
    rows+=["",f"El selector intervino antes del regreso en {result['exposure']['48']}, {result['exposure']['240']} y {result['exposure']['720']} mundos de 64, respectivamente. El azar recibió las mismas edades, ramas, dosis y reversiones en cada vida. La precisión y los intervalos corresponden a esta familia de juegos.","",
           "## Reaprendizaje y coste","","| Método | Partidas para recuperar tras 48 / 240 / 720 | Recuperan tras 720 | A / B / C finales en la vida larga | Coeficientes lógicos medios |","|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        d=table["720"][arm]
        rows.append(f"| {NAMES[arm]} | {' / '.join(f(table[str(k)][arm]['time']) for k in GAPS)} | {d['recovered']}/{d['eligible']} | {' / '.join(map(f,d['final']))} | {f(d['logical'])} |")
    e=table["720"]["atribucion"]["events"]
    rows+=["","La recuperación se examina cada cuatro partidas desde el regreso. Entran sólo mundos con al menos 70 % en A al salir con el conservador. Se asignan 48 partidas a quienes agotan el presupuesto. Los coeficientes lógicos excluyen la memoria de experiencias y la reserva de las matrices densas.",
           "",f"Antes del regreso de 720 partidas, el selector atenuó {e.get('atenua',0)} patrones, confirmó {e.get('borra',0)} borrados y revirtió {e.get('restaura',0)} atenuaciones. La actividad física se registra aparte del rendimiento.",
           "","## Continuidad en procesos nuevos","",f"Se cargaron {len(checks)} testigos independientes. En {sum(c['pending'] for c in checks)} había un patrón atenuado pendiente. Los restantes se tomaron al terminar la ausencia. Coincidieron {sum(c['exams'] for c in checks)} exámenes posteriores, {sum(c['decisions'] for c in checks)} decisiones estructurales posteriores, las huellas de acciones y recompensas y los 64 estados terminales. La réplica de los tramos posteriores consumió {sum(c['episodes'] for c in checks)} partidas adicionales.",
           "","[Protocolo y umbrales](PROTOCOLO.md) · [Resultados por mundo](artifacts/resultados.json) · [Auditoría](artifacts/cierre.json)"]
    path.write_text("\n".join(rows)+"\n")
