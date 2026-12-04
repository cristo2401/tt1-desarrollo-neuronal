"""Generate the research report and a contrast plot from the sealed results."""
from pathlib import Path
import numpy as np
from base64tt import ROOT,OUT,PANELS
from common53 import check
from campaign_r8 import seal
from neurodev_galaxy2.durability import load_json

def number(x,digits=2,signed=False):
    return format(x,("+" if signed else "")+"."+str(digits)+"f").replace("-", "−").replace(".",",")

def pair_table(results,section,rows):
    panels=list(results["panels"].values())
    def cell(p,key,scale,signed):
        item=p["estimates"].get(key)
        if not item or not item["n"]:return "sin casos"
        a,b=item["ci"]
        return number(scale*item["mean"],2,signed)+" ["+number(scale*a,2,signed)+" a "+number(scale*b,2,signed)+"]"
    return "\n".join(["| "+section+" | Principal [IC 95 %] | Réplica [IC 95 %] |","|---|---:|---:|",
                     *["| "+label+" | "+" | ".join(cell(p,key,scale,signed) for p in panels)+" |" for label,key,scale,signed in rows]])

def chart(g,b):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sets=[(g,[("Huella al llegar","arrival"),("Huella + mentor frente a vacío, diferido","h1_vs_n0_delay"),
              ("Aporte docente con huella, diferido","h1_vs_h0_delay"),("Interacción huella × mentor","interaction"),
              ("Anatomía dinámica frente al banco fijo","dynamic_vs_fixed_delay")],"Tras una lesión")]
    if b:sets.append((b,[("Huella elegida frente a cuerpo nuevo","birth_eng_elegido_vs_neutro"),
                         ("Elegida frente a huella al azar","birth_eng_elegido_vs_eng_azar"),
                         ("Elegida frente a somática elegida","birth_eng_elegido_vs_som_elegido"),
                         ("Huella elegida frente a azar, D distante a 32","D32_far_eng_elegido_vs_eng_azar")],"En un descendiente"))
    fig,axes=plt.subplots(len(sets),1,figsize=(9,3*len(sets)+.6),layout="constrained",squeeze=False)
    for ax,(out,keys,title) in zip(axes[:,0],sets,strict=True):
        ax.axvline(0,color="#777",linewidth=.8)
        for j,(label,panel) in enumerate(zip(("Principal","Réplica"),out["panels"].values(),strict=True)):
            for t,(_,key) in enumerate(keys):
                it=panel["estimates"][key];v=it["mean"]*100;l,h=np.array(it["ci"])*100
                ax.errorbar(v,t+(j-.5)*.19,xerr=np.array([[max(0,v-l)],[max(0,h-v)]]),fmt="o" if not j else "s",
                            color=("#135d82","#ac5515")[j],ms=4,capsize=2,label=label if t==0 else None)
        ax.set_yticks(range(len(keys)),[a for a,_ in keys]);ax.invert_yaxis();ax.set_title(title,loc="left",weight="bold")
        ax.grid(axis="x",alpha=.2);ax.spines[["right","top"]].set_visible(False);ax.legend(loc="lower right",frameon=False)
        ax.set_xlabel("Diferencia de precisión equilibrada (puntos porcentuales)")
    dest=OUT/"contrastes.png";fig.savefig(dest,dpi=170);plt.close(fig)
    return dest

def report():
    check(OUT/"audit_seal.json");check(OUT/"integration_results_seal.json")
    g=load_json(OUT/"integration_results.json");alloc=load_json(OUT/"allocation.json");audit=load_json(OUT/"audit.json")
    birth=g["birth_gate"]
    if birth:check(OUT/"birth_results_seal.json")
    b=load_json(OUT/"birth_results.json") if birth else None
    panels=list(g["panels"].values());n=g["n"]
    def pair(obj,key):
        return " y ".join(number(100*v["estimates"][key]["mean"],2,True) for v in obj["panels"].values())+" pp"
    def row(label,key,scale=100,signed=True):return label,key,scale,signed
    result=["# Phase 6.4 · Regeneración, enseñanza y herencia",
            f"Restaurar la huella aprendida de 12 bytes cambió la precisión al llegar en **{pair(g,'arrival')}** en principal y réplica. Tras cuatro visitas a otras tareas, el efecto de sumar un mentor a la huella fue **{pair(g,'h1_vs_h0_delay')}**. La interacción entre memoria y enseñanza fue **{pair(g,'interaction')}**.",
            ("Se alcanzó el umbral preespecificado de interacción positiva." if g["synergy"] else
             "Se alcanzó el umbral preespecificado de sustitución parcial." if g["substitution"] else
             "La interacción quedó por debajo de la evidencia exigida para declarar complementariedad supra-aditiva o sustitución parcial replicada."),
            "## Recuperar la capacidad anterior",
            f"Se ejecutaron ocho vidas piloto y dos paneles de {n} vidas nuevas. Cada vida tuvo cuatro lectores del alumno para texto, actividad humana, escritura japonesa e imágenes, cuatro lectores independientes para los mentores externos y dos capacidades anatómicas. Las lesiones válidas en cuerpos dinámicos fueron "+
            " y ".join(f"{v['counts']['eligible_paired']} de {v['counts']['attempt_paired']}" for v in panels)+
            ". Se exigió que el alumno supiera resolver A y que perder la rama produjera daño observable en otro soporte. Los mentores se asignaron entre los calificados y se incluyeron las sustituciones por práctica autónoma.",
            pair_table(g,"Precisión equilibrada en A (%)",[
                row("Antes de lesionar","prelesion",100,False),row("Después de lesionar","lesioned",100,False),
                row("Al implantar la huella","h0_arrival",100,False),row("Fin de práctica con huella y mentor","h1_end",100,False),
                *[row(s,k+"_delay",100,False) for s,k in (("Sin huella, práctica propia tras interferencia","n0"),("Sólo mentor tras interferencia","n1"),
                                                        ("Sólo huella tras interferencia","h0"),("Huella y mentor tras interferencia","h1"))]]),
            pair_table(g,"Diferencias pareadas en A (pp)",[row("Restaurar la huella antes de practicar","arrival"),
                row("Huella y mentor frente a práctica sola, diferido","h1_vs_n0_delay"),row("Añadir mentor sin huella, diferido","n1_vs_n0_delay"),
                row("Añadir mentor con huella, diferido","h1_vs_h0_delay"),row("Añadir huella con mentor, diferido","h1_vs_n1_delay"),
                row("Interacción al acabar la práctica","interaction_immediate"),row("Interacción tras cuatro visitas, primaria","interaction"),
                row("Huella frente a rejilla convencional, al llegar","h0_vs_grid0_arrival"),row("Huella frente a rejilla, con mentor y retraso","h1_vs_grid1_delay"),
                row("Huella frente a sólo rutas, con mentor y retraso","h1_vs_map1_delay"),row("Huella frente a contenido permutado, con mentor y retraso","h1_vs_wrong1_delay"),
                row("Mentoría gradual frente a constante con huella, diferido","h1_vs_h_const_delay")]),
            "Los dos mecanismos se aplicaron al mismo checkpoint y recibieron las mismas cuotas de etiquetas. En la condición asistida el mentor elige qué ejemplos ve el alumno. Al retirarlo sólo sigue el estado nativo del alumno. El efecto de interacción mide cuánto cambia el beneficio de enseñar por haber restaurado una rama.",
            pair_table(g,"Recuperación y conservación",[
                row("Ejemplos hasta recuperar A, práctica sola","n0_restore_cost",1,False),row("Ejemplos hasta recuperar A, huella y mentor","h1_restore_cost",1,False),
                row("Ahorro de ejemplos, conjunta frente a práctica","h1_vs_n0_saved",1),
                row("Censurados a 96 con práctica sola (%)","n0_censored",100,False),row("Censurados a 96 con huella y mentor (%)","h1_censored",100,False),
                row("Cambio medio de otras tareas desde antes de lesionar, conjunta (pp)","h1_others_change"),
                row("Peor cambio entre las otras tres, conjunta (pp)","h1_worst_other_change"),
                row("Efecto en otras tareas de añadir mentor a la huella (pp)","h1_vs_h0_others"),
                row("Efecto en otras tareas de añadir huella al mentor (pp)","h1_vs_n1_others")]),
            "El umbral de recuperación es la precisión del mismo cuerpo antes de la lesión menos 2 pp. Se observan lotes de 16, con 96 como coste restringido cuando se acaba la lección sin alcanzarlo. Los ejemplos de soporte estructural se cobran por separado.",
            "## Anatomía y aprendizaje de una regla distinta",
            "El banco fijo tiene replay y comparte el controlador, el presupuesto nominal y los ejemplos del organismo dinámico. Los pares de lesiones válidas en ambos bancos fueron "+
            " y ".join(str(p["counts"]["matched_anatomy"]) for p in panels)+". La comparación es condicional a esos pares y a los menús legales de cada anatomía.",
            pair_table(g,"Condición conjunta y transferencia",[
                row("Dinámico frente a fijo al llegar (pp)","dynamic_vs_fixed_arrival"),row("Dinámico frente a fijo en A diferida (pp)","dynamic_vs_fixed_delay"),
                row("Dinámico frente a fijo en otras tareas (pp)","dynamic_vs_fixed_others"),row("Dinámico frente a fijo en D distante a 32 (pp)","dynamic_vs_fixed_far_D32"),
                row("D cercana a 32, replay nativo (%)","h1_near_D32",100,False),row("D distante a 32, replay nativo (%)","h1_far_D32",100,False),
                row("D distante a 192, replay nativo (%)","h1_far_D192",100,False),row("A tras D distante, replay nativo (%)","h1_far_A_after",100,False),
                row("Otras tres tras D distante, replay nativo (%)","h1_far_others_after",100,False)]),
            "Para la regla D se bifurca el mismo alumno después de la interferencia y se conservan las ocho plazas adicionales por actualización. El filtro selectivo sustituye hasta cuatro recuerdos cuyo gradiente compartido se opone al de los ocho ejemplos de soporte de D. Su control aleatorio sustituye exactamente el mismo número en cada paso. La alternativa de ocho reemplazos practica más ejemplos actuales con las plazas del replay.",
            pair_table(g,"Replay en D distante",[
                row("Plazas sustituidas por paso, selectivo","replay_selectivo_far_slots",1,False),
                row("Selectivo frente a aleatorio igualado, D a 32 (pp)","replay_diff_selectivo_far_32"),
                row("Selectivo frente a aleatorio igualado, D a 192 (pp)","replay_diff_selectivo_far_192"),
                row("Selectivo frente a aleatorio igualado, otras tras D (pp)","replay_diff_selectivo_far_others"),
                row("Selectivo frente a aleatorio igualado, A tras D (pp)","replay_diff_selectivo_far_A"),
                row("Ocho reemplazos frente a replay nativo, D a 32 (pp)","replay_diff_actual_far_32"),
                row("Ocho reemplazos frente a replay nativo, A tras D (pp)","replay_diff_actual_far_A"),
                row("Ocho reemplazos frente a replay nativo, otras tras D (pp)","replay_diff_actual_far_others")]),
            ("El filtro superó al reemplazo aleatorio igualado en el desenlace fijado y conservó las otras tres dentro del margen." if g["replay_gain"] else
             "El filtro selectivo quedó sin una ventaja replicada que satisficiera conjuntamente los criterios de adquisición y conservación.") ]
    if birth:
        result+=["## B5 · Qué puede recibir un descendiente",
                 f"El efecto de restauración al llegar abrió el piloto de herencia. Dos paneles adicionales de {n} vidas formaron progenitores, cada uno con tres escrituras por dominio. Al recién nacido se le transmitió un paquete y se reiniciaron el cuerpo, el router y el replay. Conservó el lector sensorial del progenitor y conoció el dominio. La selección se realizó con soporte público anterior a la prueba.",
                 pair_table(b,"Precisión en A al nacer (%)",[
                    row("Genotipo con cuerpo neutral","birth_neutro",100,False),row("Huella local al azar","birth_eng_azar",100,False),
                    row("Última huella local","birth_eng_ultimo",100,False),row("Huella local seleccionada","birth_eng_elegido",100,False),
                    row("Última copia somática cuantizada","birth_som_ultimo",100,False),row("Copia somática seleccionada","birth_som_elegido",100,False),
                    row("Lectura somática exacta de 132 bytes","birth_exacto",100,False)]),
                 pair_table(b,"Efectos pareados en el descendiente (pp)",[
                    row("Huella elegida frente a huella aleatoria al nacer, primaria","birth_eng_elegido_vs_eng_azar"),
                    row("Huella elegida frente a cuerpo nuevo al nacer","birth_eng_elegido_vs_neutro"),
                    row("Huella elegida frente a última al nacer","birth_eng_elegido_vs_eng_ultimo"),
                    row("Huella elegida frente a copia somática elegida al nacer","birth_eng_elegido_vs_som_elegido"),
                    row("Huella elegida frente a huella aleatoria, D cercana a 32","D32_near_eng_elegido_vs_eng_azar"),
                    row("Huella elegida frente a huella aleatoria, D distante a 32","D32_far_eng_elegido_vs_eng_azar"),
                    row("Huella elegida frente a caja vacía, D distante a 32","D32_far_eng_elegido_vs_neutro"),
                    row("Huella elegida frente a huella aleatoria, retención de A tras D distante","A_after_far_eng_elegido_vs_eng_azar")]),
                 ("La selección sobre soporte anterior superó el umbral material frente a sortear una huella homóloga en los dos paneles." if b["selection_beats_random"] else
                  "La superioridad material de elegir frente a sortear una huella homóloga quedó pendiente."),
                 pair_table(b,"Velocidad en una regla desconocida",[
                    row("D cercana, ejemplos restringidos con huella elegida","eng_elegido_near_cost",1,False),
                    row("D cercana, ejemplos restringidos con cuerpo nuevo","neutro_near_cost",1,False),
                    row("D distante, ejemplos restringidos con huella elegida","eng_elegido_far_cost",1,False),
                    row("D distante, ejemplos restringidos con cuerpo nuevo","neutro_far_cost",1,False),
                    row("D distante, censurados con huella elegida (%)","eng_elegido_far_censored",100,False),
                    row("D distante, censurados con cuerpo nuevo (%)","neutro_far_censored",100,False)]),
                 "La velocidad usa el primer punto observado sobre azar +20 pp y un máximo de 192 presentaciones. La decisión estructural inicial puede usar ocho etiquetas de soporte. Los cuerpos comparten el mismo flujo de D y las primeras 64 presentaciones de entrenamiento son ejemplos distintos. La precisión al nacer en A responde a una capacidad ya conocida por el progenitor. La curva de D mide por separado la adaptación a una regla inédita de la misma interfaz.",
                 "## Dos genotipos con el cuerpo reiniciado",
                 "Se cargaron dos políticas de decisión aprendidas en R13. Ambas arrancaron con el mismo cuerpo vacío y el mismo lector, vivieron los mismos ocho encuentros sin profesor y luego recibieron una regla nueva. Esta comparación mide el efecto de cambiar el controlador con sus cabezales congelados. B5 cubre una generación y las dos políticas históricas.",
                 pair_table(b,"j_enriched frente a u_natural",[
                     row("Decisiones estructurales distintas durante el desarrollo (%)","genes_history_divergence",100,False),
                     row("Decisiones distintas al introducir D distante (%)","genes_far_different_decision",100,False),
                     row("Efecto en D cercana a 32 (pp)","genes_near_32"),row("Efecto en D distante a 32 (pp)","genes_far_32"),
                     row("Efecto en D distante a 192 (pp)","genes_far_192"),row("Efecto en A tras D distante (pp)","genes_far_A_after")])]
    result+=["## Presupuesto, incertidumbre y reproducción",
             f"El piloto fijó {n} vidas por panel con una desviación conservadora de {number(alloc['spread']*100)} pp. La potencia simulada para detectar un cambio de 2 pp bajo esa dispersión fue {number(alloc['powers'][str(n)]*100,1)} %. "+
             ("Se llegó al máximo previsto y quedó por debajo del objetivo del 80 %. Los intervalos observados permiten distinguir los efectos grandes de las preguntas todavía imprecisas." if alloc["ceiling"] else "Se alcanzó el objetivo previsto del 80 %."),
             "Cada intervalo remuestrea vidas completas 10 000 veces. Capacidades, dominios, docentes, lesiones y gemelos permanecen juntos dentro de una vida. La inferencia está condicionada a estos cuatro corpus y particiones. Son lectores y trayectorias nuevas con jueces disjuntos dentro de 6.4. Parte del material crudo fue público en 6.3. Las diferencias por dominio, calendario, replay, genotipo y alternativas de codificación son secundarias.",
             "La práctica de A cobra 144 candidatos etiquetados, 96 presentados, 24 de soporte y 48 plazas de replay. Las consultas nominales son 0, 72 o 144 por caso según el tratamiento. El tutor se preparó con cuatro visitas de 192 presentaciones por candidato a mentor, con cuatro candidatos disponibles por vida y dominio. En B5 son tres paquetes candidatos por formato y dominio. Se cobran las evaluaciones en soporte usadas para elegir y se entrega un paquete. El recuento suma las consultas de los gemelos como exposiciones contrafactuales. El formato aprendido necesita una tabla compartida de 2 048 bytes. La rejilla escalar evita esa tabla.",
             f"La auditoría cubrió {audit['counts'].get('audited_lesion_twins',0):,} gemelos lesionados, {audit['counts'].get('audited_births',0):,} nacimientos y {audit['counts']['actual_queries']:,} consultas registradas. Repitió inferencia nativa sobre exámenes, verificó exclusión de IDs y reconstruyó intervenciones y trayectorias de referencia. Los lectores se entrenaron en la RTX 5090 en el entorno Mamba del proyecto y las vidas pequeñas se ejecutaron en paralelo en CPU.",
             "La campaña se puede reanudar con `bash phase6/phase6_4/run.sh all`. La orden `bash phase6/phase6_4/run.sh verify` comprueba los hashes. El JSON de estimaciones incluye los resultados por dominio, los contrastes secundarios, los recuentos y el número efectivo de vidas de cada intervalo. [Protocolo](PROTOCOL.md) · [Particiones sensoriales](SENSORES.md) · [Asignación](artifacts/allocation.json) · [Integración](artifacts/integration_results.json)"+
             (" · [Descendencia](artifacts/birth_results.json)" if birth else "")+" · [Auditoría](artifacts/audit.json) · [Gráfico](artifacts/contrastes.png)"]
    resources=["| Etapa | Vidas | Lectores ajustados | Ajuste y codificación pública en GPU (s de reloj) | Generación de trayectorias (s de reloj) | CPU sumada de simulación (s) |",
               "|---|---:|---:|---:|---:|---:|"]
    for stage,label in (("pilot","Piloto"),("confirm","Integración"),("birth","B5")):
        if stage=="birth" and not birth:continue
        nlife=8 if stage=="pilot" else n
        prep=load_json(OUT/f"sensors/{stage}_public_cost.json")
        timing=load_json(OUT/f"{stage}_trajectories_cost.json")["wall_s"]
        cpu=sum(load_json(OUT/"traces"/f"{panel}_{i:03}.json")["cpu_s"] for panel in PANELS[stage] for i in range(nlife))
        resources.append(f"| {label} | {nlife*len(PANELS[stage])} | {prep['models']} | {number(prep['wall_s'],1)} | {number(timing,1)} | {number(cpu,1)} |")
    result.insert(-1,"\n".join(resources))
    result.insert(-1,"El reloj de generación mide la etapa desde su invocación y puede ser menor cuando ya existen vidas guardadas, como en el piloto de instrumentación. La CPU suma la simulación registrada para cada vida. El tiempo sensorial incluye guardar y codificar ejemplos. La selección mantiene los subconjuntos nativos históricos de 8 clases de texto, 6 de actividad, 8 de caracteres y 8 de objetos. Las salidas de cada regla agrupan estas clases en 4, 3, 2 y 4 categorías, respectivamente.")
    result.insert(-1,pair_table(g,"Restauración al llegar, por dominio (pp)",[
        row(domain,"domain_"+str(k)+"_arrival") for k,domain in enumerate(("Texto, 20 Newsgroups","Movimiento corporal, UCI HAR","Caracteres, Kuzushiji-49","Objetos, CIFAR-100"))]))
    if birth:
        result.insert(-1,pair_table(b,"Elegir la huella frente a sortearla al nacer, por dominio (pp)",[
            row(domain,"domain_"+str(k)+"_eng_elegido_vs_eng_azar") for k,domain in enumerate(("Texto, 20 Newsgroups","Movimiento corporal, UCI HAR","Caracteres, Kuzushiji-49","Objetos, CIFAR-100"))]))
    fig=chart(g,b);dest=ROOT/"RESULTS.md";dest.write_text("\n\n".join(result)+"\n")
    seal(OUT/"delivery_seal.json",[ROOT/"report64.py",dest,fig,OUT/"audit_seal.json",OUT/"integration_results_seal.json",
                                 *([OUT/"birth_results_seal.json"] if birth else [])])
    print(dest,flush=True)
