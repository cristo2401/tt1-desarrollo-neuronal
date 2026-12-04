import json
import statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/'resultados'
LABELS={'cnn':'CNN convencional','mlp_compacta':'Red densa compacta (72, 128)',
        'historica':'Diccionario original','visual':'Diccionario CIFAR-100','adapter':'Parches sin programa',
        'adapter_tasa':'Parches sin programa (tasa igualada)','raw':'Programa sin diccionario','historica_barajada':'Bloques originales barajados',
        'visual_barajada':'Bloques CIFAR barajados'}


def read(path):
    return json.loads(path.read_text())


def es(x, signed=False):
    return format(x,'+.2f' if signed else '.2f').replace('.',',')


def contrast(entry):
    return f"{es(entry['mean'],True)} [{es(entry['lo'],True)}, {es(entry['hi'],True)}]"


def main():
    exam=read(OUT/'examen.json')
    groups=exam['arms']
    comp=exam['contrasts']
    sels=read(OUT/'seleccion.json')
    sels['adapter_tasa']={'score':{'lr':.001}}
    labels=list(LABELS)
    means={k:statistics.mean(r['accuracy'] for r in g) for k,g in groups.items()}
    fig,(ax,dx)=plt.subplots(1,2,figsize=(13,5.2),gridspec_kw=dict(width_ratios=[1.35,1]))
    colors={'cnn':'#314a66','mlp_compacta':'#314a66','historica':'#087969','visual':'#b15118'}
    for y,k in enumerate(labels):
        values=[r['accuracy'] for r in groups[k]]
        shade=colors.get(k,'#66717b')
        ax.plot(values, y+np.linspace(-.18,.18,5),'o',color=shade,alpha=.42,ms=4)
        ax.plot(means[k],y,'D',color=shade,ms=6)
    ax.set_yticks(range(len(labels)),[LABELS[k] for k in labels])
    ax.set_xlabel('Acierto en el examen oficial (%)')
    ax.set_title('Cada punto es un entrenamiento',loc='left',fontweight='bold')
    ax.invert_yaxis()
    controls=('mlp_compacta','adapter','adapter_tasa','raw','historica_barajada')
    for y,k in enumerate(controls):
        entry=comp['historica-'+k]
        lo,m,hi=entry['lo'],entry['mean'],entry['hi']
        dx.plot([lo,hi],[y,y],color='#087969',lw=2)
        dx.plot(m,y,'D',color='#087969')
    dx.axvline(0,color='#777777',lw=1,ls='--')
    dx.set_yticks(range(len(controls)),['Red densa compacta','Parches sin programa','Parches (tasa igualada)','Programa sin diccionario','Bloques barajados'])
    dx.set_ylim(len(controls)-.5,-.5)
    dx.set_xlabel('Diferencia en puntos porcentuales (IC del 95 %)')
    dx.set_title('Diccionario original frente a cada control',loc='left',fontweight='bold')
    for a in (ax,dx):
        a.grid(axis='x',alpha=.2)
        a.spines[['top','right','left']].set_visible(False)
    fig.suptitle('CIFAR-100 · Clasificación de las 100 categorías',fontsize=16,fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT/'comparacion.png',dpi=180,bbox_inches='tight')
    plt.close(fig)
    lines=['# Diccionarios de bloques en CIFAR-100','',
           'Cada modelo clasifica imágenes RGB de 32 × 32 entre 100 categorías. Se entrenan los pesos desde cero. Se transfiere la arquitectura de los bloques originales y se evalúa también una biblioteca inducida con datos de CIFAR-100. La unidad de repetición es la semilla del entrenamiento final.','',
           '## Examen oficial','',
           'Esta presentación reúne nueve condiciones con entre 232.436 y 243.900 parámetros. El criterio de tamaño se aplicó al preparar el informe, después del examen. Se evaluaron 10.000 imágenes, con 100 de cada clase. Cada columna de semilla usa el mismo orden de entrenamiento en todos los modelos. La tasa se seleccionó antes de abrir el examen. El tiempo corresponde al entrenamiento en GPU y excluye escritura de checkpoints, búsqueda y evaluación.','',
           '| Modelo | Media (%) | 184911 | 184912 | 184913 | 184914 | 184915 | Parámetros | Tasa inicial | Segundos por ajuste |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in labels:
        rs=groups[k]
        lines.append('| '+' | '.join([LABELS[k],es(means[k]),*[es(r['accuracy']) for r in rs],
                                  f"{rs[0]['parameters']:,}".replace(',','.'),
                                  str(sels[k]['score']['lr']).replace('.',','),es(statistics.mean(r['training_seconds'] for r in rs))])+' |')
    lines+=['','## Qué cambia al usar los bloques','',
            'Diferencias emparejadas por semilla, en puntos porcentuales. Los intervalos t descriptivos se calculan entre cinco entrenamientos y son condicionales a una sola selección de arquitecturas.','',
            '| Comparación | Original [IC 95 %] | Visual [IC 95 %] |','|---|---:|---:|']
    for k in ('mlp_compacta','cnn','adapter','adapter_tasa','raw','barajada','apagada'):
        values=[comp[a+'-'+(a+'_barajada' if k=='barajada' else k)] for a in ('historica','visual')]
        label=LABELS.get(k,{'barajada':'Los mismos bloques barajados en el menú','apagada':'Mismo checkpoint con el programa apagado'}.get(k))
        lines.append('| '+' | '.join([label,*[contrast(v) for v in values]])+' |')
    lines+=['',f"Diccionario visual frente al original, {contrast(comp['visual-historica'])} puntos.",'',
            '## Procedencia y costes','',
            'Se reservaron 5.000 imágenes para inducir la biblioteca y otras 5.000 para seleccionar modelos. Los ajustes definitivos usaron 45.000 imágenes, lotes de 256 y 3.150 actualizaciones. El control de parches conserva la misma proyección y cabeza que los modelos con programa. Las referencias exploraron tres tasas de aprendizaje y cada biblioteca exploró ocho candidatos. Se igualó la práctica final, y los presupuestos de búsqueda y el cómputo por paso difieren.','',
            'Con 48 programas no hubo fragmentos elegibles. La ampliación exploratoria a 128 programas generó nueve bloques, tres de ellos también presentes entre los 24 originales. Se mantuvieron las condiciones de soporte y compresión del extractor original. El finalista original incorporó una transformación lineal y escritura de estado. El visual incorporó ReLU seguida de tanh. El banco ofrece estructuras, con pesos nuevos en cada expansión.','',
            'Se invoca el programa sobre dos mitades de una imagen y su estado se reinicia en la imagen siguiente. Esta prueba mide transferencia a clasificación visual estática. La memoria entre tareas, el crecimiento en línea y la reutilización de pesos preentrenados corresponden a otras preguntas.','',
            'Los contrastes contra el control barajado comparan ganadores de búsquedas independientes y pueden emparejar raíces distintas. Un hash distinto certifica un programa estructuralmente distinto. Dos programas pueden emitir la misma salida. Apagar un programa en un checkpoint ya entrenado mide dependencia en inferencia, mientras que entrenar un modelo sin programa mide cuánto puede conseguir ese modelo por sí mismo.','',
            'Los intervalos secundarios son descriptivos y carecen de ajuste por comparaciones múltiples. Quedan disponibles los aciertos por clase, las predicciones, las semillas y los hashes de los 45 checkpoints incluidos en esta comparación.','',
            '[Protocolo y enmienda](PROTOCOLO.md) · [Examen y contrastes](resultados/examen.json) · [Predicciones](resultados/predicciones.npz) · [Pesos sellados](resultados/cierre_previo_al_examen.json) · [Gráfico](resultados/comparacion.png)']
    lines[4:4]=['## Lectura del resultado','',
        'El modelo con el diccionario original (233.205 parámetros) alcanzó 31,16 % de acierto. Superó a la red densa compacta (243.900 parámetros, 25,38 %) en los cinco entrenamientos. La ventaja media fue de 5,78 puntos porcentuales, con un intervalo del 95 % de 5,21 a 6,34. La CNN, también de tamaño similar (242.884 parámetros), logró 59,38 %.','',
        'La comparación con el mismo clasificador visual depende de su ajuste. A la misma tasa, añadir el programa original ganó 1,02 puntos. Con la tasa elegida por validación, el clasificador de parches sin programa logró 31,79 % y superó al modelo con el bloque. Apagar el programa después del entrenamiento redujo su acierto a 19,49 %. La red aprendió a usar esa ruta, y el control entrenado sin ella encontró otra solución a la tarea.','',
        'La biblioteca adaptada a CIFAR-100 obtuvo 30,64 %. En este presupuesto de búsqueda, la extracción de bloques frecuentes produjo una biblioteca pequeña y no mejoró la transferencia del diccionario original.','']
    audit=read(OUT/'auditoria_orden.json')['root_pairs']
    pred=np.load(OUT/'predicciones.npz')
    eq={a:sum(r['exact_same_logits'] for r in rs) for a,rs in audit.items()}
    seeds_identical=sum(np.array_equal(pred[f'historica_{r["seed"]}'],pred[f'historica_barajada_{r["seed"]}']) for r in groups['historica'])
    costs={}
    for label,path in [('Búsqueda de fuentes',OUT/'descubrimiento'),('Selección',OUT/'ajustes_seleccion')]:
        fits=[read(p) for p in path.glob('*.json')]
        fits=[f for f in fits if f['kind'] in LABELS]
        costs[label]=(len(fits),sum(f['steps'] for f in fits),sum(f['seconds'] for f in fits))
    lines[-1:-1]=['## Orden, dependencia y presupuesto medidos','',
        f'En las primeras 256 imágenes de selección, a inicialización común, {eq["historica"]} de ocho parejas originales y {eq["visual"]} de ocho parejas visuales produjeron logits exactamente iguales tras barajar. Entre el ganador original y su control barajado, {seeds_identical} de cinco semillas coincidieron en sus 10.000 predicciones finales. El programa ganador escribe estado y carece de una operación posterior de lectura que influya en las clases.','',
        'El control adicional iguala la tasa del adaptador sin programa a 0,001. Se declaró después de seleccionar las tasas y antes del examen. Las nueve condiciones presentadas acumulan 141.750 actualizaciones de entrenamiento final.','']
    for k,(n,steps,seconds) in costs.items():
        lines.insert(-1,f'{k} comprendió {n} ajustes breves, {steps:_} actualizaciones y {es(seconds)} segundos medidos en esos ajustes.'.replace('_','.'))
        lines.insert(-1,'')
    lines.insert(-1,'[Diagnóstico de las permutaciones](resultados/auditoria_orden.json)')
    lines.insert(-1,'')
    (HERE/'RESULTADOS.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    main()
