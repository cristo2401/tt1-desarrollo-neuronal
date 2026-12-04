import json
import statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUT=HERE/'resultados'


def read(path):
    return json.loads(path.read_text())


def pct(value):
    return f'{value:.2f}'.replace('.',',')


def pp(value):
    return f'{value:+.2f}'.replace('.',',')


def ci(row):
    return f"{pp(row['mean'])} puntos (IC del 95 % de {pp(row['lo'])} a {pp(row['hi'])})"


def main():
    ex=read(OUT/'examen.json')
    sel=read(OUT/'seleccion.json')
    seal=read(OUT/'cierre_preexamen.json')
    old=read(HERE.parent/'cifar100_bloques/resultados/examen.json')
    summary=ex['summaries']
    diff=ex['differences']
    winner,other=sel['winner'],sel['alternative']
    chosen=seal['chosen']
    old_mean={k:statistics.mean(r['accuracy'] for r in old['arms'][k]) for k in ('historica','cnn')}
    seed_test=next(r for r in ex['results']['winner'] if r['seed']==chosen['seed'])
    cnames={'hibrida':'Convoluciones residuales y diccionario','parches':'Parches jerárquicos y diccionario'}
    if winner['family']=='hibrida':
        distribution='449.288 parámetros en el extractor convolucional, 14.112 en la interfaz con la cuadrícula y 136.600 en el clasificador'
    else:
        distribution='240.992 parámetros en el extractor de parches, 16.392 en la interfaz con la cuadrícula y 342.616 en el clasificador'
    titles={'winner':cnames[winner['family']],'identity':'Mismo cuerpo con identidad en lugar del programa','alternative':cnames[other['family']],'alternative_identity':'Control identidad de '+other['family']}
    body=['# Red con diccionario de 600.000 parámetros en CIFAR-100','',
          f"El modelo elegido en validación usa **{titles['winner'].lower()}** y el programa **{winner['variant']}**. Sobre las 10.000 imágenes oficiales, obtuvo **{pct(summary['winner']['espejo']['mean'])} %** de acierto medio en cinco semillas con la imagen y su espejo, y **{pct(summary['winner']['simple']['mean'])} %** con una sola vista. Los pesos de todas las redes se ajustaron desde cero.",'',
          '## Clasificación de las 100 clases','',
          '| Modelo | Parámetros entrenables | Semillas | Acierto con una vista | Acierto con imagen y espejo |','|---|---:|---:|---:|---:|']
    for k in ('winner','identity','alternative','alternative_identity'):
        rs=summary[k]
        body.append(f"| {titles[k]} | 600.000 | {len(rs['simple']['individual'])} | {pct(rs['simple']['mean'])} % | {pct(rs['espejo']['mean'])} % |")
    body.extend([f"| Diccionario original del experimento anterior | 233.205 | 5 | {pct(old_mean['historica'])} % | — |",
                 f"| CNN convencional del experimento anterior | 242.884 | 5 | {pct(old_mean['cnn'])} % | — |",'',
                 f"A una vista, el cambio frente a la red original fue de **{pp(summary['winner']['simple']['mean']-old_mean['historica'])} puntos porcentuales**. Se entrenó durante 100 épocas frente a 18. Esta diferencia recoge los efectos combinados del tamaño, la arquitectura y la receta de entrenamiento.",'',
                 '## Qué aportó el diccionario','',
                 f"Frente al control entrenado con el mismo cuerpo y presupuesto, la diferencia emparejada fue de **{ci(diff['winner_minus_identity_espejo'])}** con espejo y **{ci(diff['winner_minus_identity_simple'])}** con una vista. Ambos recibieron las mismas imágenes y aumentos, y cada uno eligió su tasa con los mismos dos valores candidatos. Los intervalos describen variación entre cinco semillas sobre una única partición y búsqueda.",
                 '',f"Sustituir el programa por la identidad después de entrenar el ganador cambió el acierto a {pct(summary['winner']['sustituido_por_identidad']['mean'])} %. La ventaja de conservar el programa en esos mismos pesos fue de {ci(diff['winner_minus_sustituido'])}. Apagar toda la rama dio {pct(summary['winner']['rama_apagada']['mean'])} %. Estas intervenciones miden la dependencia de los pesos entrenados.",
                 '','## Selección y procedencia de los bloques','',
                 'Se reutilizaron combinaciones de la biblioteca histórica GRID de 24 bloques. Se contrastaron tres programas y dos formas de procesar la imagen. Una separa píxeles en parches contiguos sin solapamiento y la otra añade convoluciones espaciales 3×3 y conexiones residuales. En las dos, el programa original actúa sobre una cuadrícula 4×4 y puede transmitir estado entre dos bandas de la misma imagen. Las proyecciones aprendidas conectan los bloques con la red. El control sustituye el programa por una función identidad y conserva esas proyecciones y todos sus parámetros.', '',
                 '| Cuerpo | Programa finalista | Tasa elegida | Acierto en validación a 30 épocas |','|---|---|---:|---:|'])
    for q in (winner,other,*sel['controls'].values()):
        body.append(f"| {q['family']} | {q['variant']} | {str(q['rate']).replace('.',',')} | {pct(100*q['correct']/q['n'])} % |")
    body+=['',f"En el cuerpo alternativo, la ventaja frente a su propio control a tres semillas fue de {ci(diff['alternative_minus_identity_espejo'])} con imagen y espejo."]
    row=read(OUT/'programas.json')[winner['variant']]
    body+=['', 'Operaciones del programa ganador, en orden: '+' → '.join(g['kind'] for g in row['builder']['base']['genes'])+'.',
           '',f"El modelo distribuye sus 600.000 pesos entrenables en {distribution}. Las primitivas de este programa operan sobre los valores de entrada y el estado.",
           '',f"El checkpoint entregado se eligió por validación antes de abrir el examen (semilla {chosen['seed']}, {pct(100*chosen['correct']/chosen['n'])} % en validación). Como modelo individual, alcanzó {pct(seed_test['percentage']['simple'])} % con una vista y {pct(seed_test['percentage']['espejo'])} % con imagen y espejo. El promedio de cinco modelos de la tabla corresponde a cinco entrenamientos por separado.",
           '','## Uso de los pesos','',
           'Desde la raíz del proyecto, esta orden carga el checkpoint e imprime las cinco clases más probables para una imagen RGB. El preprocesamiento utiliza las estadísticas guardadas con el modelo. La entrada se ajusta a 32 × 32 píxeles.','',
           '```bash','source phase5_GALAXY/galaxy_5/galaxy_5_2_r2/env.sh','mamba run -n ml-repro-pytorch python cifar100_bloques_600k/inferir.py /ruta/a/imagen.png','```','',
           '[Modelo entrenado](modelo_600k.pt) · [Inferencia](inferir.py) · [Protocolo](PROTOCOLO.md) · [Semillas y contrastes](resultados/examen.json) · [Programas y origen](resultados/programas.json) · [Predicciones](resultados/predicciones.npz)']
    (HERE/'RESULTADOS.md').write_text('\n'.join(body)+'\n')


if __name__=='__main__':
    main()
