from ajustar import OUT, SEEDS, Images, fit, init, read


if __name__=='__main__':
    init()
    sel=read(OUT/'seleccion.json')
    spec=sel['controls'][sel['alternative']['family']]
    data=Images()
    for seed in SEEDS[:3]:
        fit(data,'final',spec['family'],'identidad',spec['rate'],seed,100)
