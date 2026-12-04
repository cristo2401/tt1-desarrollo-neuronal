"""Diagnóstico posterior, sólo en flechas públicas, de la fuerza del ancla anterior a M8."""
from base72 import load_json
from diseno81 import commit
from diseno84 import OUT,AUX
from vida84 import births,memory_world,reference,arrow_train


def diagnose():
    cases=[]
    for row in load_json(OUT/"cohortes.json")["rows"]:
        p,side=row["p"],row["side"]
        children,names,_=births(row)
        group=[children[names.index(k)] for k in AUX]
        w=memory_world(p,side)
        cuts=[reference(w,group)]
        for block,task in enumerate((0,2)):
            for e in range(48):
                arrow_train(w,group,task,block,e)
            cuts.append(reference(w,group))
        summary=load_json(OUT/"vidas"/f"l{p:02d}"/f"lado{side}"/"resumen.json")
        assert cuts[-1]==summary["pre"]
        cases.append(dict(p=p,side=side,reads=cuts))
    return commit(OUT/"diagnostico_publico.json",dict(purpose="exploratorio, sólo familias públicas",cases=cases))


if __name__=="__main__":
    diagnose()
