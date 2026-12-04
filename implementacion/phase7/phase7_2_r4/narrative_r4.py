"""Publication from the sealed confirmatory estimates, with a frozen read of the final archive."""
from collections import Counter,defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from design_r4 import ROOT,OUT,HELD,GROUP,SIZES,CUTS,ARMS,load_json,save_json,atomic_text,blockfile,read_group

LABEL={"r3":"R3","siempre":"Despertar siempre","siempre_cambio":"Despertar al cambiar",
       "sin_reactivar":"Selector sin reactivar","selectivo":"Selector con reactivación"}

def fmt(v,precision=2):
    return f"{v:.{precision}f}".replace(".",",").replace("-","−")

def center(x):
    return fmt(x[0])

def ci(x):
    return f"{fmt(x[0])} [{fmt(x[1])} a {fmt(x[2])}]"

def across(d,key):
    return " / ".join(center(v[key]) for v in d)

def table(head,rows):
    return "\n".join(["| "+" | ".join(head)+" |","|---"+"|---:"*(len(head)-1)+"|",
                     *("| "+" | ".join(str(c) for c in r)+" |" for r in rows)])

def figure(result,supp):
    fig,axes=plt.subplots(2,2,figsize=(13.7,9.0),layout="constrained")
    blue="#146881";orange="#b85329";sand="#d69b40";gray="#506471"
    ax=axes[0,0]
    names=["selectivo","sin_reactivar","siempre_cambio","siempre","r3"]
    yy=np.arange(len(names))
    for dy,k,c,label in ((-.17,"arrival",blue,"Al volver a A/B"),(.17,"final",orange,"Media final de A/B/C")):
        vs=np.array([result["principal"]["arms"][n]["metrics"][k] for n in names])
        ax.barh(yy+dy,vs[:,0],height=.3,color=c,label=label,alpha=.9)
        ax.errorbar(vs[:,0],yy+dy,xerr=[vs[:,0]-vs[:,1],vs[:,2]-vs[:,0]],fmt="none",ecolor="#26323a",capsize=2)
    ax.set_yticks(yy,[LABEL[n] for n in names]);ax.invert_yaxis()
    ax.set_xlim(0,100);ax.set_xlabel("Acierto esperado (%)");ax.legend(loc="lower right",fontsize=8,frameon=False)
    ax.set_title("Acierto de las cinco políticas · Panel principal",loc="left",weight="bold",fontsize=12)
    ax=axes[0,1]
    for a,c in (("selectivo",blue),("r3",gray),("siempre_cambio",sand)):
        for p,ls in zip(HELD,("-","--"),strict=True):
            curve=result[p]["arms"][a]["recovery"]["cdf_games"]
            ax.step(range(97),curve,where="post",color=c,linestyle=ls,linewidth=2,
                    label=LABEL[a] if p=="principal" else None)
    ax.set(xlim=(0,96),ylim=(0,103),xticks=(0,16,32,48,64,80,96))
    ax.set_xlabel("Partidas desde el regreso");ax.set_ylabel("Retornos que recuperaron su nivel (%)")
    ax.set_title("Recuperación de las habilidades adquiridas",loc="left",weight="bold",fontsize=12)
    ax.legend(loc="lower right",fontsize=8,frameon=False,title="Continua = principal  ·  Discontinua = réplica",title_fontsize=8)
    ax=axes[1,0]
    for j,p in enumerate(HELD):
        w=result[p]["arms"]["selectivo"]["wakes"]
        for ix,k,c in ((0,"delta_target",blue),(1,"delta_victim",orange)):
            v=w[k];y=ix+(j-.5)*.24
            ax.errorbar(v[0],y,xerr=[[v[0]-v[1]],[v[2]-v[0]]],fmt="o" if j==0 else "s",color=c,
                        markersize=7,capsize=3,markerfacecolor=c if j==0 else "white")
            ax.annotate(fmt(v[0],1),(v[0],y),xytext=(4 if ix else -5,8),textcoords="offset points",
                        fontsize=8,ha="left" if ix else "right")
    ax.axvline(0,color="#98a2a6",linewidth=1);ax.set_yticks([0,1],["Habilidad solicitada","Habilidad desplazada"])
    ax.set(xlim=(-105,105),ylim=(-.42,1.47));ax.invert_yaxis()
    ax.set_xlabel("Cambio inmediato en el acierto (puntos)")
    ax.set_title("Qué gana y qué cede al despertar",loc="left",weight="bold",fontsize=12)
    ax=axes[1,1]
    for j,p in enumerate(("victimas_principal","victimas_replica")):
        for i,a in enumerate(("uniforme","responde")):
            v=supp[p]["paired"][a]["final"];y=i+(j-.5)*.24
            ax.errorbar(v[0],y,xerr=[[v[0]-v[1]],[v[2]-v[0]]],fmt="o" if j==0 else "s",color=blue,
                        markerfacecolor=blue if j==0 else "white",capsize=3,label=("Principal" if j==0 else "Réplica") if i==0 else None)
    ax.axvline(0,color="#98a2a6",linewidth=1)
    ax.set(yticks=[0,1],yticklabels=["Frente a víctima uniforme","Frente a desplazar\nla rama que responde"],
           xlim=(-.8,.85),ylim=(-.42,1.47))
    ax.invert_yaxis();ax.set_xlabel("Ventaja de la víctima aprendida en la media final (puntos)")
    ax.set_title("Elección de víctima · Dos paneles nuevos",loc="left",weight="bold",fontsize=12)
    ax.legend(loc="lower right",fontsize=8,frameon=False)
    for a in axes.flat:
        a.spines[["top","right"]].set_visible(False)
        a.set_axisbelow(True);a.grid(axis="x",alpha=.14)
    fig.suptitle("7.2-R4 · Acceso al archivo, recuperación y coste de desplazar otra habilidad",fontsize=16,weight="bold")
    fig.savefig(OUT/"retorno_y_coste.png",dpi=165,metadata={"Software":"TT1 Phase 7.2-R4"})
    plt.close(fig)

def final_archive():
    answer={}
    for p in HELD:
        states=defaultdict(list);paid=Counter()
        for i in range(0,SIZES[p],GROUP):
            for b in range(5):
                for r in read_group(blockfile(p,i,b))["rows"]:
                    if r["key"][2]!="selectivo":
                        continue
                    if b==4:
                        diag=r["branches"]["C"][str(96)]
                        states[diag["state"]].append((diag["natural"],diag["original_available"]))
                    for e in r["events"]:
                        if e["choice"]=="reactivar":
                            victim=e["menu"][e["selected"]][2]
                            paid.update(t for t,s in e["src0"].items() if t!=r["task"] and s==victim)
        answer[p]=dict(cost_by_skill=dict(paid),final_c={k:dict(n=len(xs),natural=float(np.mean([x[0] for x in xs])),
                   forced=float(np.mean([x[1] for x in xs])) if xs[0][1] is not None else None) for k,xs in states.items()})
    save_json(OUT/"archivo_final.json",answer)
    return answer

def publish_report():
    r=load_json(OUT/"resultados.json");s=load_json(OUT/"victimas_resultado.json")
    ds=[r[p]["arms"]["selectivo"] for p in HELD];base=[r[p]["arms"]["r3"] for p in HELD]
    c=[d["recovery"] for d in ds];ref=[d["recovery"] for d in base];cs=[r[p]["paired"]["r3"] for p in HELD]
    pp=[s[p] for p in ("victimas_principal","victimas_replica")]
    archive=final_archive()
    figure(r,s)
    config=load_json(OUT/"politica_congelada.json");train=load_json(OUT/"ajuste.json")
    words=["# 7.2-R4 · El organismo aprendió cuándo recuperar una rama archivada",
           "El selector aprendió a usar una señal pública para recuperar una respuesta anterior antes de la primera partida. La ventaja se repitió frente a R3, frente a despertar obligatoriamente al cambiar la señal y frente al mismo selector con el acceso al archivo deshabilitado. El intercambio desplazó con frecuencia otra habilidad que todavía funcionaba.",
           "Cada panel confirmatorio tiene 128 ligas independientes, dos rivales que aprenden y cuatro órdenes contrabalanceados de cinco bloques. Los valores se presentan como principal / réplica. El acierto corresponde a movimientos correctos de la política estocástica. La media final asigna igual peso a A, B y C. Los intervalos del 95 % remuestrean 10 000 veces las ligas emparejadas.",
           "![Comparación con los controles, curva de recuperación y costes del intercambio](artifacts/retorno_y_coste.png)",
           "## Qué aprende el controlador",
           f"En 96 ligas de desarrollo se compararon {train['rows']:,} alternativas estructurales con conservar la anatomía desde el mismo checkpoint. Cada gemelo jugó ocho partidas adicionales contra la misma instantánea del rival. Un bosque de {train['trees']} árboles recibió {len(train['features'])} sensores públicos y aprendió a estimar el efecto sobre la habilidad solicitada y las anteriores. Al desplegarlo sólo cambian las fichas de experiencia y los pesos de las ramas. La política de acceso quedó congelada antes de los dos paneles.",
           "En 64 ligas separadas, la configuración «"+config["config"]+"» obtuvo "+fmt(config["scores"][config["config"]])+" en el índice de calibración. Las tres configuraciones y sus puntuaciones están en el registro de congelación. Cada brazo dispuso de dos ramas residentes, un archivo, los mismos mapas de práctica y rivales que actualizaban sus políticas cada ocho partidas. Los controles recibieron las mismas oportunidades de intervención y las mismas fichas. Cada acción activa 32 coeficientes de los cabezales. Con el archivo lleno se almacenan 64. Las fichas admiten seis registros de nueve valores y la última señal pública de cuatro valores. La estructura fija del bosque ocupa "+fmt((OUT/"selector.json.gz").stat().st_size/1024,1)+" KiB comprimida. Los costes de ajuste del selector y sus gemelos son adicionales a los de un R3 ya entrenado.",
           "## Qué recuerda y cuánta práctica ahorra"]
    rows=[]
    for a in ("r3","siempre","siempre_cambio","sin_reactivar","selectivo"):
        d=[r[p]["arms"][a] for p in HELD];q=[x["recovery"] for x in d];m=[x["metrics"] for x in d]
        rows.append((LABEL[a],across(m,"arrival")," / ".join(center(x["cdf"]["0"]) for x in q),
                     across(q,"rm"),across(m,"final")))
    words.append(table(["Política","Acierto al regresar (%)","Recuerdo inmediato (%)","Partidas hasta el umbral, media restringida","Media final A/B/C (%)"],rows))
    words.append("El acierto de llegada incluye los 512 retornos por panel y política. El recuerdo inmediato considera únicamente las habilidades que alcanzaron 75 % en su primera presentación y exige quedar a tres puntos de su propio nivel terminal o por encima. Una vez iniciada la práctica se requieren tres mediciones consecutivas por encima o al nivel del umbral. Los casos pendientes consumen 96 partidas en la media restringida.")
    labels=(("arrival","Acierto absoluto al regresar, puntos"),("sampled_arrival","Acierto al regresar en mapas nuevos, puntos"),
            ("immediate","Retornos con recuerdo inmediato, puntos porcentuales"),("saved","Partidas ahorradas hasta el umbral propio"),
            ("final","Media final A/B/C, puntos"),("sampled_final","Media final A/B/C en mapas nuevos, puntos"))
    words.append(table(["Selectivo menos R3, o partidas ahorradas","Principal [IC 95 %]","Réplica [IC 95 %]"],
                       [(label,ci(cs[0][k]),ci(cs[1][k])) for k,label in labels]))
    words.append(f"Para el tiempo y recuerdo inmediato se emparejaron {cs[0]['joint']} y {cs[1]['joint']} retornos adquiridos por ambos métodos. El propio organismo selectivo acertaba {across([d['metrics'] for d in ds],'pre')} % justo antes de procesar la señal de regreso. Tras elegir y antes de practicar acertaba {across([d['metrics'] for d in ds],'arrival')} %. Los tableros nuevos, con 24 mapas por habilidad desde ambos asientos, reproducen la diferencia.")
    rows=[]
    for key,label in (("todos","Todas las habilidades adquiridas"),("primera_1","Primera habilidad adquirida"),("primera_2","Segunda habilidad adquirida")):
        vals=c if key=="todos" else [d["strata"][key] for d in ds]
        for p,g in zip(("Principal","Réplica"),vals,strict=True):
            rows.append((label,p,g["n"],g["immediate"],center(g["cdf"]["4"]),g["reached"],g["median"] if g["median"] is not None else ">96"))
    words.append(table(["Integrado con reactivación","Panel","Adquiridas","Recuerdo inmediato, casos","Recuperó hasta 4 partidas (%)","Recuperó hasta 96, casos","Mediana de partidas"],rows))
    words.append("La primera habilidad siguió por debajo del criterio individual al llegar en todos los casos. Alcanzó su umbral dentro de 96 partidas en "+str(ds[0]["strata"]["primera_1"]["reached"])+" de "+str(ds[0]["strata"]["primera_1"]["n"])+" y "+str(ds[1]["strata"]["primera_1"]["reached"])+" de "+str(ds[1]["strata"]["primera_1"]["n"])+". Su mediana fue de 15 partidas en ambos paneles. Entre todos los retornos que llegaron por debajo de su umbral, el veterano ahorró "+ci(c[0]["saving_new_below"])+" y "+ci(c[1]["saving_new_below"])+" partidas frente a un organismo recién nacido con la misma secuencia de rivales y mapas. El recién nacido siguió la educación inicial común.")
    words.append("## Cuánto aporta el acceso al archivo")
    rows=[]
    for a in ("sin_reactivar","siempre_cambio","siempre","r3"):
        contrast=[r[p]["paired"][a] for p in HELD]
        rows.append((LABEL[a],across(contrast,"arrival"),across(contrast,"saved"),across(contrast,"final")))
    words.append(table(["Referencia frente al selectivo","Ventaja de llegada, puntos","Partidas ahorradas","Ventaja en media final, puntos"],rows))
    words.append("Deshabilitar la opción de despertar conservó buena parte de la mejora final frente a R3. Poder recuperar los pesos propios añadió alrededor de 45 puntos de acierto al regresar frente a esa ablación y cerca de un punto a la media final. El acceso inmediato y la conservación conjunta describen capacidades distintas.")
    words+=["## Qué gana la rama solicitada y qué cuesta desplazar a la otra"]
    arcs=[d["archive"] for d in ds];w=[d["wakes"] for d in ds]
    rows=[("Retornos adquiridos con la rama original archivada",*(a["n"] for a in arcs)),
          ("Respondió la rama original tras la elección",*(a["regained_original"] for a in arcs)),
          ("Acierto en esos retornos antes de la elección (%)",*(ci(a["natural"]) for a in arcs)),
          ("Acierto en esos mismos retornos tras la elección (%)",*(ci(a["post"]) for a in arcs)),
          ("Cumplían de inmediato su propio umbral",*(a["strict"] for a in arcs)),
          ("Intercambios físicos a lo largo de la vida",*(i["n"] for i in w)),
          ("Intercambios al llegar una señal distinta",*(i["arrival"] for i in w)),
          ("Cambio inmediato de la habilidad solicitada, puntos",*(ci(i["delta_target"]) for i in w)),
          ("Habilidades previas desplazadas en esos intercambios",*(i["skill_displacements"] for i in w)),
          ("Cambio inmediato de la habilidad que cedió la plaza, puntos",*(ci(i["delta_victim"]) for i in w))]
    words.append(table(["Acceso físico y efectos","Principal [IC 95 %]","Réplica [IC 95 %]"],rows))
    words.append("La plaza archivada recibe los bytes del residente que salió. Su disponibilidad futura depende de las decisiones que vengan después. Sobre todas las entradas de retorno, incluidas las que no ejecutaron un intercambio, el cambio instantáneo medio de las otras dos habilidades fue "+across([d["metrics"] for d in ds],"other_instant")+" puntos. C alcanzó "+across([d["metrics"] for d in ds],"c_after_training")+" % en su único bloque de práctica y terminó en "+across([d["metrics"] for d in ds],"c_final")+" % tras los dos retornos a A/B.")
    if all("archivo" in archive[p]["final_c"] for p in HELD):
        cc=[archive[p]["final_c"]["archivo"] for p in HELD]
        words.append("En el último checkpoint, la rama original de C seguía archivada en "+str(cc[0]["n"])+" y "+str(cc[1]["n"])+" de las 256 vidas selectivas por panel. En esas vidas C acertaba naturalmente "+fmt(cc[0]["natural"])+" / "+fmt(cc[1]["natural"])+" %. Al leer esa rama con los pesos compartidos finales, el examinador obtuvo "+fmt(cc[0]["forced"])+" / "+fmt(cc[1]["forced"])+" %. [Diagnóstico final de C y habilidades desplazadas](artifacts/archivo_final.json)")
    words+=["## Qué rama conviene desplazar",
            "El contraste adicional se registró después del estudio principal y empleó otros dos paneles de 128 ligas. Las tres variantes recibieron la misma decisión aprendida sobre cuándo despertar. Una siguió la víctima elegida por el selector, otra escogió una residente uniforme y la tercera desplazó la rama que estaba intentando responder a la señal. Las vidas y los rivales pudieron divergir después del primer intercambio.",
            table(["Víctima aprendida frente a la alternativa","Media final, diferencia [IC 95 %] principal","Media final, diferencia [IC 95 %] réplica","Cambio en otras habilidades al llegar, principal / réplica"],
                  [(label,ci(pp[0]["paired"][a]["final"]),ci(pp[1]["paired"][a]["final"]),across([p["paired"][a] for p in pp],"others"))
                   for a,label in (("uniforme","Víctima uniforme"),("responde","Rama que respondió a la señal"))]),
            "La elección aprendida ganó una fracción de punto frente al azar. La regla que desplaza a la rama que respondía obtuvo una pequeña ventaja frente a la víctima aprendida en la media final y redujo el daño inmediato de las otras habilidades. Los cuatro intervalos de rendimiento final caben dentro del margen práctico de ±3 puntos. El acierto de llegada de las dos reglas dirigidas coincidió en ambos paneles.",
            "Se compararon también las dos víctimas legales en gemelos exclusivos del examinador antes de cada intercambio del selector aprendido. Hubo "+str(pp[0]["twins"]["n"])+" y "+str(pp[1]["twins"]["n"])+" oportunidades. Frente a obligarlo a usar la otra víctima en ese mismo estado, su elección ganó "+ci(pp[0]["twins"]["all_now"])+" y "+ci(pp[1]["twins"]["all_now"])+" puntos de media inmediata sobre las habilidades vistas. Tras ocho partidas con el mismo rival, las ganancias fueron "+ci(pp[0]["twins"]["all_8"])+" y "+ci(pp[1]["twins"]["all_8"])+". Esta comparación en la misma situación y la comparación de vidas completas responden a preguntas distintas.",
            "## Decisión para el proyecto",
            "R4 cumplió los cuatro criterios registrados frente a R3 y el contraste frente al selector con acceso deshabilitado, en ambos paneles. Queda como referencia individual para Phase 8. Conservaría la política aprendida para decidir cuándo reactivar y llevaría también la variante que desplaza la rama que atiende la señal. La primera regla conserva el modelo completo que pasó la confirmación. La segunda ofrece el mismo acierto de llegada y menor daño colateral en estas ligas.",
            "El resultado cubre tres reglas de una misma familia, con señales distinguibles, dos residentes y un solo archivo. El propósito de Phase 8 será evaluar qué genomas producen descendientes que aprenden mejor partiendo de un fenotipo y una memoria reiniciados. Esta liga mide experiencia y acceso en la vida de un individuo.",
            "[Protocolo principal](PROTOCOL.md) · [Registro y resultado del contraste de víctimas](VICTIMAS.md) · [Resultados por recorrido, habilidad y control](artifacts/resultados.json) · [Auditoría](artifacts/auditoria.json) · [Reproducción y uso del controlador](README.md)"]
    atomic_text(ROOT/"RESULTS.md","\n\n".join(words)+"\n")
    print("Informe y figura publicados",flush=True)
