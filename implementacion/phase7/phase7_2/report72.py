"""Release the registered outcomes, clustered contrasts, matrices and handoff to future research."""
from pathlib import Path
import numpy as np
from base72 import (OUT,ROOT,PREV,PANELS,ARMS,FAMILIES,unit,boot,ci,load_json,save_json,seal,verify,
                    worker_lock,atomic_text,sha)
from stats72 import stats
from evidence72 import secondary
from audit72 import audit
from figures72 import draw,LABELS
from handoff72 import reserve


def num(x,d=2):
    return f"{x:,.{d}f}".replace(",","_").replace(".",",").replace("_"," ").replace("-","−")


def fmt(e):
    return f"{num(e['mean'])} [{num(e['lo'])}, {num(e['hi'])}]"


def row(label,*values):
    return "| "+" | ".join((label,*values))+" |"


def table_contrast(d,k,label):
    return row(label,*[fmt(d[p]["estimates"][k]) for p in PANELS])


def comparison_with_collector(results,p,arm):
    xs=[v[f"normal/{arm}/media"]-v["normal/recolector/media"] for v in results[p]["leagues"]]
    return ci(xs,boot(p,len(xs)))


def manuscript(main,sec,audit_data):
    sel=load_json(OUT/"registro.json")["precision"]["choice"]
    n,pairs=sel["n"],sel["pairs"]
    def means(data,k):
        return " / ".join(num(data[p]["estimates"][k]["mean"]) for p in PANELS)
    def e(k):
        return means(main,k)
    def se(k):
        return means(sec,k)
    def pair(k,label):
        return table_contrast(main,k,label)
    tab=["| Medida en puntos | Principal [IC 95 %] | Réplica [IC 95 %] |","|---|---:|---:|"]
    txt=["# Phase 7.2 · Qué aportó el archivo de rivales","",
         "**Para TT1 dinámico, entrenar con un archivo uniforme y entrenar contra la versión reciente fueron equivalentes dentro del margen de tres puntos.** Ante cuatro familias nuevas, la diferencia archivo menos reciente fue de "+e("primario")+" puntos (principal / réplica). La decisión que más cambió el resultado fue mantener la anatomía adquirida y dejar que se ajustaran los pesos.","",
         f"Cada panel tuvo {n} unidades emparejadas independientes. De cada nacimiento se formaron cuatro ligas con dos jugadores, que practicaron 96 partidas por jugador en la arena. El examen asignó el mismo peso a ambos miembros y a las cuatro familias reservadas. Se jugaron los dos asientos de {pairs} mapas por liga y configuración. La escala es 100 por victoria, 50 por empate y 0 por derrota. El intervalo remuestrea ligas emparejadas. [Protocolo previo](PROTOCOL.md) · [Registro y potencia](artifacts/registro.json)","",
         "## Efecto del archivo y de la anatomía","",*tab,
         pair("primario","Archivo menos reciente, organismo dinámico (primario)"),
         pair("normal/archivo_fija","Archivo menos reciente, anatomía fijada"),
         pair("normal/fija_menos_din_reciente","Fijada menos dinámica, régimen reciente"),
         pair("normal/fija_menos_din_archivo","Fijada menos dinámica, régimen con archivo"),
         pair("normal/interaccion","Diferencia entre efectos del archivo, dinámica menos fijada"),"",
         "Los dos intervalos del primario quedaron completos dentro de [−3, +3]. En el brazo de anatomía fija, el límite superior del principal superó por poco +3. La sensibilidad de signos emparejados del dinámico dio p = "+" y ".join(num(main[p]["p_sign"],3) for p in PANELS)+". La equivalencia se decidió por el margen prerregistrado y sus intervalos.","",
         "| Jugador | Puntuación global P / R | Densidad P / R | Carrera P / R | Huella P / R | Pared P / R |","|---|---:|---:|---:|---:|---:|"]
    for arm in (*ARMS,"recolector"):
        txt.append(row(LABELS[arm],*[e(f"normal/{arm}/{k}") for k in ("media",*FAMILIES)]))
    txt+=["","Densidad puntuó zonas con varios recursos visibles. Carrera estimó quién llegaría primero. Huella mantuvo en memoria un objetivo perdido de vista y Pared recorrió obstáculos con una prioridad de giro. El recolector alcanzó "+e("normal/recolector/media")+" ante esos mismos rivales. Al jugar directamente contra el recolector, el gemelo con anatomía fijada y muestreo reciente obtuvo "+e("normal/fija_reciente/vs_recolector12")+" puntos y el dinámico reciente "+e("normal/din_reciente/vs_recolector12")+". Son dos exámenes distintos.","",
          row("Condición","Peor familia por liga P / R","Familias con ≥50 (%) P / R","Terreno con barreras P / R"),
          "|---|---:|---:|---:|"]
    for arm in (*ARMS,"recolector"):
        txt.append(row(LABELS[arm],e(f"normal/{arm}/peor"),e(f"normal/{arm}/cobertura"),e(f"barreras/{arm}/media")))
    txt+=["","La peor familia se identifica por separado en cada liga. Las familias y el terreno con barreras son los incluidos en el protocolo. Los resultados de la réplica utilizan configuraciones distintas dentro de cada familia. [Principal por liga, rival y asiento emparejado](artifacts/principal_resultado.json) · [Réplica](artifacts/replica_resultado.json)","",
          "![Curva de generalización en ambos paneles](artifacts/curvas.png)","",
          "## Qué rivales se usaron y qué se conservó",""]
    groups=audit_data["groups"]
    arch=[groups[p]["arms"]["din_archivo"] for p in PANELS]
    txt += [f"Por panel, las ligas dinámicas jugaron {num(arch[0]['prior_exposures'],0)} veces contra una versión estrictamente anterior. La antigüedad media fue de {num(arch[0]['mean_age'])} y {num(arch[1]['mean_age'])} bloques. En 320 observaciones públicas comunes, la distancia de variación total media entre las distribuciones de acciones del rival histórico y del contemporáneo fue de {num(arch[0]['tv'],3)} y {num(arch[1]['tv'],3)} sobre 1. El archivo sí cambió el oponente y su conducta. El primer bloque produjo pesos y cintas idénticos entre regímenes con igual anatomía. [Uso efectivo del archivo](artifacts/auditoria.json)","",
            "Frente a once referencias comunes, el olvido descriptivo es el máximo de los cuatro cortes menos la puntuación final, promediado sobre los rivales. Incluye variación de examen. Las referencias externas son versiones de dos ligas independientes y permanecieron ajenas a los archivos privados.","",
            *tab,pair("din/archivo_olvido","Cambio del olvido por el archivo, dinámico"),
            pair("fija/archivo_olvido","Cambio del olvido por el archivo, anatomía fijada"),
            pair("barreras/archivo_din","Archivo menos reciente, dinámico en mapas con barreras"),
            pair("cpu/din_archivo-din_reciente","Archivo menos reciente, dinámico a igual CPU"),
            pair("cpu/fija_archivo-fija_reciente","Archivo menos reciente, anatomía fijada a igual CPU"),"",
            "| Condición | Referencias externas inicial P / R | Al final P / R | Olvido sobre once referencias P / R |","|---|---:|---:|---:|"]
    for arm in ARMS:
        txt.append(row(LABELS[arm],e(arm+"/externas0"),e(arm+"/externas12"),e(arm+"/olvido")))
    txt+=["","La matriz enfrenta las versiones finales y dos versiones anteriores con el recolector. El número en las etiquetas indica episodios de liga por miembro. La fila recibe la puntuación. Los totales de victorias, empates y derrotas, partidas efectivas y los intervalos individuales y simultáneos están guardados por celda. La diagonal acredita ambas perspectivas de los mismos encuentros. En esta matriz aparecieron "+
          str(len(main['principal']['matrix']['cycles']['puntuales']))+" y "+str(len(main['replica']['matrix']['cycles']['puntuales']))+" ciclos de tres por estimación puntual. Los ciclos sostenidos por los intervalos simultáneos fueron "+
          str(len(main['principal']['matrix']['cycles']['simultaneos']))+" y "+str(len(main['replica']['matrix']['cycles']['simultaneos']))+". Esta comprobación cubre las siete versiones elegidas.","",
          "![Resultados de la matriz por panel](artifacts/matriz.png)","",
          "## Cuándo costó cambiar de rama","",
          "En el bloque 9 se clonó cada jugador dinámico antes de decidir una transacción. Un gemelo la ejecutó y el otro la omitió. Se evaluaron frente al mismo recolector, Alternante y una versión de liga externa. Ambos practicaron cuatro veces más con las operaciones estructurales bloqueadas. La recompensa, las observaciones previas y el rival fijado se mantuvieron emparejados. Cada panel aporta 192 intervenciones en 48 unidades independientes.","",
          "| Decisión observada | Casos P / R | Efecto inmediato P / R | Tras cuatro partidas, principal [IC 95 %] | Tras cuatro partidas, réplica [IC 95 %] |","|---|---:|---:|---:|---:|"]
    for key,label in (("todas","Todas"),("reusar","Reusar"),("crecer","Crecer"),("reactivar","Reactivar"),
                      ("podar","Podar"),("archivar","Archivar una rama"),("proteger","Proteger"),
                      ("retorno_previo_negativo","Retorno previo negativo"),("retorno_previo_no_negativo","Retorno previo ≥0")):
        vals=[sec[p]["groups"][key] for p in PANELS]
        txt.append(row(label," / ".join(str(v["events"]) for v in vals)," / ".join(num(v["now"]["mean"]) if v["events"] else "s/d" for v in vals),
                       *[fmt(v["four"]) if v["events"] else "s/d" for v in vals]))
    txt+=["","Una transacción de crecimiento también puede retirar o archivar una rama y redirigir una tarea. El resultado cuantifica ejecutar la operación completa tal como la eligió R13. El coste tras cuatro partidas persistió en ambos paneles para las decisiones que incluían crecer. Reusar tuvo estimaciones mucho más próximas a cero. Protección tuvo muy pocos casos. Estos subgrupos describen decisiones ya elegidas por el controlador y los intervalos secundarios son individuales. El horizonte fue de cuatro partidas. [Intervenciones del principal](artifacts/principal_secundarios.json) · [Réplica](artifacts/replica_secundarios.json)","",
          "![Efecto de ejecutar u omitir una transacción](artifacts/transacciones.png)","",
          "## Readaptación al salir de la liga","",
          "Después de sellar los exámenes se tomaron copias de los checkpoints finales. Cada liga recibió una familia nueva contrabalanceada y practicó 32 encuentros. El gemelo congelado reprodujo exactamente la llegada. El área de la curva descuenta esa puntuación inicial. La patrulla A se evaluó antes y después de esa práctica y al regresar hasta el episodio 16.","",
          "| Condición | B al llegar P / R | B32 P / R | Ganancia media de curva P / R | Cambio en A P / R | Recupera A a 16 (%) P / R | Episodios restringidos P / R |","|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        txt.append(row(LABELS[arm],*[se(arm+"/"+k) for k in ("B0","B32","ganancia","retencion","recupera","episodios")]))
    txt+=["",*tab,table_contrast(sec,"din/archivo_ganancia","Archivo menos reciente, ganancia en readaptación dinámica"),
          table_contrast(sec,"fija/archivo_ganancia","Archivo menos reciente, ganancia en readaptación con anatomía fijada"),"",
          "El efecto del archivo sobre la readaptación del dinámico fue positivo en el principal y más incierto en la réplica. Esta comparación secundaria no cumplió una ventaja consistente en ambos paneles. La recuperación considera el primer corte en que A vuelve a su nivel previo menos tres puntos. Los casos censurados cuentan como 16 episodios en el tiempo restringido.","",
          "## Coste, integridad y entrega","",
          f"El piloto de ingeniería y las doce unidades de calibración proyectaron {num(100*sel['dual_sign'],1)} % de probabilidad de detectar el signo en ambos paneles a un efecto real de +3. La probabilidad de superar además la magnitud registrada fue {num(100*sel['dual_material3'],1)} % a +3 y {num(100*sel['dual_material5'],1)} % a +5. Todos los entrenamientos de ambos paneles quedaron sellados antes de abrir familias reservadas. Todos los juicios quedaron sellados antes de readaptar copias.","",
          "| Partidas reconstruidas por panel confirmatorio | Principal | Réplica |","|---|---:|---:|"]
    for key,label in (("core_practice","Educación y práctica de liga"),("official_exams","Examen y matriz"),
                      ("transfer_practice","Práctica de readaptación y recuperación"),("transfer_exams","Exámenes de readaptación"),
                      ("transaction_exams","Exámenes de las intervenciones")):
        txt.append(row(label,*[num(groups[p]["counts"][key],0) for p in PANELS]))
    txt+=["",f"La auditoría comprobó {num(audit_data['games'],0)} partidas registradas incluyendo pilotos y referencias externas. Reconstruyó los pesos, las rutas y el reservorio de los checkpoints, y un árbitro de celdas lineales volvió a resolver las cintas de entrenamiento. Se repitieron los exámenes en orden inverso de emparejamientos y se reprodujeron las dos ramas de cada intervención. [Auditoría](artifacts/auditoria.json) · [Particiones](artifacts/particiones.json)","",
          "| Coste de los bloques de liga | CPU media por liga P / R (s) | Parámetros físicos medios P / R | Ramas residentes medias P / R |","|---|---:|---:|---:|"]
    for arm in ARMS:
        c=[groups[p]["arms"][arm]["counts"] for p in PANELS]
        txt.append(row(LABELS[arm],e(arm+"/cpu")," / ".join(num(v["parameters_sum"]/v["episodes"],1) for v in c),
                       " / ".join(num(v["resident_sum"]/v["episodes"]) for v in c)))
    perf=load_json(OUT/"perfil.json")
    bench=next(v for v in perf["benchmarks"] if v["pairs"]==16)
    wall=[load_json(OUT/(k+"_coste.json"))["seconds"] for k in ("entrenamientos","examenes","extensiones")]
    txt+=["",f"Cada actor utiliza 32 coeficientes de política por decisión, con unos 48 FLOP en los productos del actor, y un máximo de 64 coeficientes físicos incluidos el tronco, los residentes y el archivo. El tiempo de CPU incluye simulación, inferencia, actualización y desarrollo. En Mamba, el perfil de dos actores con 16 pares midió {num(bench['cpu'],0)} transiciones/s en CPU"+
          (f" y {num(bench['cuda'],0)} en la {perf['device']}" if "cuda" in bench else "")+
          f". Se usaron 16 trabajadores de CPU. Los dos paneles necesitaron {num(wall[0],1)} s de reloj para entrenamiento, {num(wall[1],1)} s para el examen y {num(wall[2],1)} s para las extensiones. La auditoría añade {num(audit_data['seconds'],1)} s. Los tiempos de las etapas excluyen preparación y generación de informes. [Perfil del equipo](artifacts/perfil.json) · [Cómo reproducirlo](README.md)","",
          "**Decisión.** Para esta arena se conserva como referencia la liga contra el rival reciente con anatomía fijada y pesos entrenables. El desarrollo dinámico queda como tratamiento experimental. El siguiente contraste informativo es exigir que una construcción compita con reutilizar la rama activa en las mismas experiencias antes de redirigir la tarea. Se podrá medir el coste inmediato y si la inversión se recupera a un horizonte mayor que cuatro partidas. La utilidad de un archivo frente a poblaciones con ciclos más marcados sigue abierta.","",
          "Phase 7 entrega los checkpoints finales, un reinicio verificado desde dos padres con historias distintas y las huellas del generador y las semillas de un juego retenido para Phase 8. Los resultados de esta liga corresponden al aprendizaje de sus jugadores. La evolvabilidad de sus descendientes queda para M8. [Receta del recién nacido](artifacts/receta_nacimiento.json) · [Reserva M8](artifacts/reserva_m8.json) · [Cierre](artifacts/cierre.json)"]
    return "\n".join(txt)+"\n"


def report(workers):
    end=OUT/"entrega_sello.json"
    if end.exists():
        verify(end)
        return
    verify(OUT/"extensiones_sello.json")
    with worker_lock(OUT/"auditoria.lock"):
        audited=audit(workers)
    sz=load_json(OUT/"registro.json")["precision"]["choice"]
    main={}
    sec={}
    for p in PANELS:
        for name,target,fn in (("resultado",main,lambda:stats(p,sz["n"],sz["pairs"])),
                               ("secundarios",sec,lambda:secondary(p,sz["n"]))):
            data=fn()
            path=OUT/(p+"_"+name+".json")
            if path.exists():
                saved=load_json(path)
                if any(saved.get(k)!=v for k,v in data.items()):
                    raise ValueError("cambió el juicio emparejado")
            else:
                save_json(path,data)
            target[p]=data
    draw(main,sec)
    atomic_text(ROOT/"RESULTS.md",manuscript(main,sec,audited))
    summary={p:dict(primary=main[p]["estimates"]["primario"],practical_equivalence=main[p]["equivalent_3"],
                    archive_wins=main[p]["archive_wins"],vs_collector_fixed_recent=comparison_with_collector(main,p,"fija_reciente"),
                    audited_condition_leagues=sz["n"]*len(ARMS),growth_four=sec[p]["groups"]["crecer"]["four"]) for p in PANELS}
    save_json(OUT/"cierre.json",dict(panels=summary,total_paired_leagues=2*sz["n"],games_verified=audited["games"],
              scope="Fase 7 / cuatro familias reservadas de MorphoArena",reference="fija_reciente",
              m8_custody_sha256=sha(OUT/"reserva_m8.json"),m8_campaigns=0))
    seal(end,[ROOT/"RESULTS.md",ROOT/"README.md",ROOT/"report72.py",ROOT/"audit72.py",ROOT/"figures72.py",
              OUT/"curvas.png",OUT/"matriz.png",OUT/"transacciones.png",OUT/"auditoria_sello.json",OUT/"registro_sello.json",
              OUT/"entrenamientos_sello.json",OUT/"examenes_sello.json",OUT/"extensiones_sello.json",OUT/"cierre.json",
              *(OUT/(p+"_"+s+".json") for p in PANELS for s in ("resultado","secundarios"))])


def verify_delivery():
    verify(OUT/"entrega_sello.json")
    reg=load_json(OUT/"registro.json")
    assert reg["confirm_outputs_at_registration"]==0
    manifest=load_json(OUT/"particiones.json")
    for s in ("registro","referencias","piloto","precision","entrenamientos","examenes","extensiones","auditoria"):
        verify(OUT/(s+"_sello.json"))
    reserve()
    total=0
    result=load_json(OUT/"cierre.json")
    for p,group in manifest["groups"].items():
        risks=[]
        for league in group:
            i=league["index"]
            home=unit(p,i)
            for f in home.glob("*_sello.json"): verify(f)
            checked=load_json(home/"auditoria.json")
            total+=sum(checked[k] for k in ("core_practice","official_exams","transfer_practice","transfer_exams","transaction_exams"))
            if p not in PANELS: continue
            actual=load_json(home/"juicio.json")["tables"]["normal"]
            # Deliberately independent calculation from signed games with nested equal family weighting.
            delta=[]
            for arm in ("din_archivo","din_reciente"):
                estimates=[]
                for family in FAMILIES:
                    margins=[g for v in actual if v["key"][:3]==["familia",arm,12] and v["key"][-1].split("/")[0]==family for g in v["margins"]]
                    assert len(margins)==2*2*2*reg["precision"]["choice"]["pairs"]
                    estimates.append(50*sum(0 if g<0 else 1 if g==0 else 2 for g in margins)/len(margins))
                delta.append(np.mean(estimates))
            risks.append(delta[0]-delta[1])
        if p in PANELS:
            checked=ci(risks,boot(p,len(group)))
            assert all(abs(checked[k]-result["panels"][p]["primary"][k])<1e-11 for k in checked)
    assert total==result["games_verified"] and not result["m8_campaigns"]
