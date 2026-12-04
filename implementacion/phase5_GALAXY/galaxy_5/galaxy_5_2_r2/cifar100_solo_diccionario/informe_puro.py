import json
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
OUT=HERE/'resultados'


def read(p):
    return json.loads(p.read_text())


def fmt(x):
    return f'{x:.2f}'.replace('.',',')


def main():
    result=read(OUT/'examen.json')
    seal=read(OUT/'cierre_preexamen.json')
    previous=read(HERE.parent/'cifar100_bloques_600k/resultados/examen.json')
    simple_baselines=read(HERE.parent/'cifar100_bloques/resultados/examen.json')
    assert previous['test_sha256']==simple_baselines['test_sha256']==result['test_sha256']
    best=result['ganador']
    choice=seal['chosen']
    arch=best.split('_')[0]
    chosen_test=next(r for r in result['resultados'][best] if r['seed']==choice['seed'])
    vals=result['resumen']
    text=['# Qué logró el diccionario GRID por sí mismo en CIFAR-100','',
          f"El modelo de bloques elegido en validación ({arch}, programa {choice['variant']}) alcanzó **{fmt(vals[best]['una_vista']['media'])} % con una vista** y **{fmt(vals[best]['espejo']['media'])} % con imagen y espejo**, como promedio de cinco entrenamientos sobre las 10.000 imágenes oficiales de 100 clases. El checkpoint entregado, semilla {choice['seed']}, logró {fmt(chosen_test['una_vista'])} % y {fmt(chosen_test['espejo'])} %, respectivamente.",'',
          '## Qué se entrenó','',
          'Los píxeles RGB de un parche de 4 × 4 forman directamente 48 valores. Los 675 programas intermedios se construyen exclusivamente con bloques del diccionario GRID histórico de 24 entradas. Cada programa aprende las dos matrices de una operación LINEAR de rango ocho. Las operaciones de reducción, activación o estado también proceden de los bloques originales. El clasificador final asigna una clase a partir de los 17 vectores de salida.','',
          '| Parte | Parámetros entrenables | Porcentaje |','|---|---:|---:|','| Entrada por reordenamiento de píxeles | 0 | 0 % |','| Programas del diccionario | 518.400 | 86,4 % |','| Lectura lineal a 100 clases | 81.600 | 13,6 % |','| Total | 600.000 | 100 % |','',
          'La elección del cableado y de los programas candidatos es humana. La selección del candidato y de la tasa usa sólo validación. Los pesos se aprenden desde cero. El modelo local aprende pesos propios por región. La variante compartida ejecuta un mismo programa con los mismos pesos en posiciones distintas. Ambas usan índices fijos para reunir señales. Todo camino entre los píxeles y el clasificador atraviesa los bloques.','',
          '## Resultados del examen','',
          '| Red | Semillas | Una vista | Imagen y espejo |','|---|---:|---:|---:|']
    for k in ('local_principal','compartida_principal','local_control','compartida_control'):
        s=vals[k]
        label={'local_principal':'Diccionario local','compartida_principal':'Diccionario con pesos compartidos','local_control':'Control lineal local','compartida_control':'Control lineal con pesos compartidos'}[k]
        text.append(f"| {label} | {len(s['espejo']['individuos'])} | {fmt(s['una_vista']['media'])} % | {fmt(s['espejo']['media'])} % |")
    text+=['','El control lineal emplea el mismo cableado, número de pesos y entrenamiento que su modelo correspondiente. Sus bloques se limitan a promediar, transformar linealmente y escribir el resultado.','']
    for k in ('local','compartida'):
        d=result['diferencia_con_control'][k]['espejo']
        text.append(f"En la arquitectura {k}, la diferencia sobre su control con imagen y espejo fue de {fmt(d['media'])} puntos porcentuales (IC descriptivo del 95 % de {fmt(d['inferior'])} a {fmt(d['superior'])}, tres semillas emparejadas).")
        text.append('')
    for key,ab in result['efecto_del_estado'].items():
        rows=result['resultados'][key]
        nombre=key.split('_')[0]
        text.extend([f"En la variante {nombre} con estado, forzar la lectura de estado a cero en las mismas redes dejó el acierto en {fmt(mean(r['espejo_estado_cero'] for r in rows))} %. La diferencia entre conservar la señal y anularla fue de {fmt(ab['media'])} puntos (IC del 95 % de {fmt(ab['inferior'])} a {fmt(ab['superior'])}). Se trata de una señal interna de una imagen.",''])
    h=previous['summaries']['winner']
    ext=previous['summaries']['alternative']
    text+=['## Referencias del proyecto','',
           f"Con los mismos datos y 100 épocas, el híbrido con convoluciones residuales y diccionario había alcanzado {fmt(h['simple']['mean'])} % a una vista y {fmt(h['espejo']['mean'])} % con espejo. La alternativa de parches de aquel estudio también tenía capas aprendidas propias y alcanzó {fmt(ext['simple']['mean'])} % a una vista.",
           '',f"En el protocolo anterior de 18 épocas, la red densa compacta de 243.900 parámetros alcanzó {fmt(mean(x['accuracy'] for x in simple_baselines['arms']['mlp_compacta']))} % a una vista y la CNN convencional de 242.884 parámetros alcanzó {fmt(mean(x['accuracy'] for x in simple_baselines['arms']['cnn']))} %. Los tamaños y el entrenamiento difieren en esas dos comparaciones.",'',
           'La prueba muestra el acierto alcanzado por estas composiciones y este cableado. Una diferencia frente al control lineal no prueba que el orden descubierto sea superior a otros bloques igualmente expresivos. El resultado tampoco fija un techo para el diccionario.','',
           '## Verificación y uso','',
           'La implementación agrupa muchos programas en operaciones por lotes. Se cotejaron salida, escritura de estado y gradientes frente al intérprete original en FP32. Además, se compararon los logits de redes completas con la ejecución de sus 675 programas uno por uno, para ambos cableados y las cuatro composiciones. Los hashes físicos de las expansiones se registraron antes del examen. Se verificó el número de pesos, la conexión de todos los nodos y la coherencia de los recuentos con las etiquetas originales. El modelo se eligió por validación antes de evaluar las 10.000 imágenes oficiales.','',
           '```bash','source phase5_GALAXY/galaxy_5/galaxy_5_2_r2/env.sh','mamba run -n ml-repro-pytorch python cifar100_solo_diccionario/inferir_puro.py /ruta/a/imagen.png','```','',
           '[Pesos](solo_diccionario_600k.pt) · [Código de la red](red_pura.py) · [Protocolo y ampliación](PROTOCOLO.md) · [Equivalencia con el intérprete](resultados/equivalencia.json) · [Resultados y semillas](resultados/examen.json)']
    (HERE/'RESULTADOS.md').write_text('\n'.join(text)+'\n')


if __name__=='__main__':
    main()
