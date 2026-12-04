"""Independent portable deployment of every compact packet and a stand-alone supplement."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import multiprocessing as mp
import numpy as np
from base64tt import OUT,ROOT,PANELS
from campaign_r8 import seal
from common53 import check
from deploy61 import restore_packet
from ecology64 import Habitat
from formats64 import CODECS,HOME_F,path,run
from life53 import Learner,balanced
from sensors53 import ARITY
from sensors64 import bank
from neurodev_galaxy2.durability import load_json,save_json,worker_lock
from report64 import number,pair_table

def register():
    end=HOME_F/"design.json"
    if end.exists():check(end);return
    source=ROOT/"FORMATOS_B5.md"
    prior=OUT/"integration_results_seal.json";check(prior)
    encoded=len(list((OUT/"sensors/judge").glob("64_b5*.npz")))
    record=HOME_F/"registration.json"
    save_json(record,dict(utc=datetime.now(timezone.utc).isoformat(),birth_exams_encoded=encoded,
                          stage="réplica del protocolo archivado" if encoded else "antes de los jueces B5"))
    seal(end,[source,record,prior,OUT/"allocation_seal.json",OUT/"design.json"])

def audit_life(job):
    p,i=job;world=Habitat(p,i,birth=True);n=0
    table=(ROOT.parent/"phase6_1/artifacts/example/product.f32").read_bytes()
    with np.load(path("public",p,i)) as f:packets,weights=f["packets"],f["weights"]
    with np.load(path("grades",p,i)) as f:expected=f["acc"]
    for k in range(4):
        x,_,native,_=bank(p,i,k,"alumno","judge");target=world.maps[world.tasks[k]][native]
        for cap in (1,2):
            j=(cap-1)*4+k
            empty=Learner("paired",cap);tag=empty.router.resolve(k,world.data["alumno",k].signature,True)
            for a,b,c in np.ndindex(2,2,3):
                data=packets[j,a,b,c].tobytes()
                received=restore_packet(empty.snapshot(),data,tag,table if CODECS[b]=="product" else b"")
                np.testing.assert_array_equal(received.readout(tag),weights[j,a,b,c])
                pred=received.body.prediction(tag,x,ARITY[k])
                np.testing.assert_allclose(balanced(pred,target,ARITY[k]),expected[j,a,b,c],atol=2e-12,rtol=0)
                n+=1
    return n

def verify():
    for filename in ("design","implementation","public_seal","grades_seal","results_seal","audit_seal","delivery_seal"):
        check(HOME_F/(filename+".json"))
    check(OUT/"birth_results_seal.json")
    print("Suplemento B5 y sus paquetes verificados.",flush=True)

def deliver(workers):
    register();run(workers)
    with worker_lock(HOME_F/".review.lock"):
        audit=HOME_F/"audit_seal.json"
        if not audit.exists():
            n=load_json(OUT/"allocation.json")["n"]
            jobs=[(p,i) for i in range(n) for p in PANELS["birth"]]
            with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("fork")) as pool:
                checks=sum(pool.map(audit_life,jobs))
            f=HOME_F/"audit.json";save_json(f,dict(portable_births=checks,lives=len(jobs)))
            seal(audit,[f,HOME_F/"results_seal.json",ROOT/"review_formats64.py",ROOT.parent/"phase6_1/deploy61.py"])
        end=HOME_F/"delivery_seal.json"
        if not end.exists():
            obj=load_json(HOME_F/"results.json")
            panels=dict(panels={p:dict(estimates=v) for p,v in obj["panels"].items()})
            def row(label,key,scale=100,sign=True):return label,key,scale,sign
            def diff(key):return " y ".join(number(100*v[key]["mean"],2,True) for v in obj["panels"].values())+" pp"
            lines=["# B5 · Qué conviene guardar en los 12 bytes",
                f"En un cuerpo nuevo, codificar la lectura completa del progenitor, incluidos los pesos comunes y los locales, mejoró la precisión al nacer en **{diff('eleccion_contenido')}** sobre guardar sólo la rama. El efecto medio de cambiar de rejilla escalar a diccionario por pares fue **{diff('eleccion_codec')}**. Ambos resultados promedian los dos niveles del otro factor.",
                "## La misma rama, los mismos progenitores y el mismo presupuesto",
                "Cada progenitor produjo tres escrituras del mismo dominio en su vida. Se ensayaron los cuatro cruces entre contenido y formato. El selector eligió en soporte anterior al nacimiento. El sorteo de escritura usó el mismo índice para las cuatro celdas, y la tercera política tomó la visita más reciente. Se implantó un solo paquete de 12 bytes en el cuerpo vacío. El recién nacido conservó el lector del progenitor y alcanzó estas precisiones sin actualizaciones.",
                pair_table(panels,"Precisión equilibrada en A al nacer con selección (%)",
                    [row(label,"eleccion_"+key,100,False) for label,key in (
                        ("Rama local con diccionario","local_product"),("Rama local con rejilla","local_fixed1"),
                        ("Tronco más rama con diccionario","efectiva_product"),("Tronco más rama con rejilla","efectiva_fixed1"))]),
                pair_table(panels,"Diferencias pareadas con selección (pp)",
                    [row(label,"eleccion_"+key) for label,key in (("Incluir tronco común, con diccionario","contenido_product"),
                    ("Incluir tronco común, con rejilla","contenido_fixed1"),("Diccionario frente a rejilla en rama local","codec_local"),
                    ("Diccionario frente a rejilla en lectura completa","codec_efectiva"),("Efecto medio del contenido","contenido"),
                    ("Efecto medio del formato","codec"),("Interacción contenido × formato","interaccion"))])]
            for key,label in (("azar","Escritura elegida al azar"),("ultima","Última escritura")):
                lines.append(pair_table(panels,label+", diferencias pareadas (pp)",[row(s,key+"_"+v) for s,v in (
                    ("Incluir tronco con diccionario","contenido_product"),("Incluir tronco con rejilla","contenido_fixed1"),
                    ("Diccionario frente a rejilla con rama local","codec_local"),("Diccionario frente a rejilla con lectura completa","codec_efectiva"),
                    ("Efecto medio del contenido","contenido"),("Efecto medio del formato","codec"),("Interacción","interaccion"))]))
            lines+=["## Interpretación",
                "Durante una reparación, el alumno conserva el tronco común y se puede restaurar la rama por separado. Al nacer con tronco reiniciado, el paquete de lectura efectiva transporta ambas contribuciones. La ventaja del contenido completo persistió al elegir la misma visita al azar o fijar la última. Los dos formatos representan el contenido con 12 bytes por transmisión. El diccionario añade una tabla compartida de 2 048 bytes. La ventaja material del contenido se replicó y el cambio de codificador quedó por debajo del umbral de 2 pp.",
                "La aportación de la huella a la tarea familiar al nacer y su aportación al aprendizaje de una regla desconocida son preguntas diferentes. Este cruce midió la primera. La velocidad en las reglas cercanas y distantes figura en el ensayo principal. [Informe de 6.4](RESULTS.md)",
                "La especificación secundaria se fijó tras la integración, antes de que se codificara un solo ejemplo de examen B5. La implementación quedó sellada después de que el proceso principal calificara B5 y antes de consultar sus resultados. Se utilizaron los mismos dos paneles y los resultados del cruce tienen carácter secundario. [Protocolo](FORMATOS_B5.md) · [Registro](artifacts/formats/registration.json)",
                f"El lector portátil reconstruyó los pesos exactos y la predicción nativa de {load_json(HOME_F/'audit.json')['portable_births']} nacimientos contrafactuales. La incertidumbre corresponde a vidas completas, con dominios y capacidades anidados. [Datos](artifacts/formats/results.json) · [Auditoría](artifacts/formats/audit.json)"]
            dest=ROOT/"FORMATOS_RESULTADOS.md";dest.write_text("\n\n".join(lines)+"\n")
            dep=[dest,audit,HOME_F/"results_seal.json",ROOT/"formatos.sh",ROOT/"review_formats64.py",OUT/"delivery_seal.json"]
            timing=HOME_F/"implementation_timing.json"
            if timing.exists():dep.append(timing)
            seal(end,dep)
        verify()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("all","register","verify"),nargs="?",default="all")
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    if args.workers<1:parser.error("workers debe ser positivo")
    if args.stage=="verify":verify()
    elif args.stage=="register":register()
    else:deliver(args.workers)
