"""Curvas descriptivas de recuperación a partir de los exámenes ya sellados."""
import gzip
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

here=Path(__file__).resolve().parent
names={"rama":"Rama por desuso","desuso":"Patrón por desuso","pareado":"Patrón al azar, igual dosis",
       "conservar":"Conservar todo","atribucion":"Patrón por consecuencias"}
colors=["#9b3b45","#836732","#9769a6","#445569","#067b70"]
raw={k:[] for k in names}
for f in sorted((here/"artifacts"/"mundos").glob("*.json.gz")):
    with gzip.open(f,"rt") as stream:
        for world in json.load(stream):
            for name in names:
                raw[name].append(np.array(world["arms"][name]["exams"])[96:109,0])
fig,ax=plt.subplots(figsize=(8.4,4.6),layout="constrained")
for (key,label),color in zip(names.items(),colors,strict=True):
    curves=np.asarray(raw[key])
    assert curves.shape==(64,13)
    ax.plot(np.arange(0,49,4),curves.mean(0),label=label,color=color,
            linestyle="--" if key=="conservar" else "-",marker="s" if key=="conservar" else "o",
            markersize=3.8,linewidth=1.7)
ax.set(xlabel="Partidas de práctica tras el regreso de A",ylabel="Acierto medio en A (%)",
       title="Recuperación de A después de 240 partidas en otras tareas",
       xticks=np.arange(0,49,8),ylim=(30,100))
ax.spines[["top","right"]].set_visible(False)
ax.grid(axis="y",alpha=.23)
ax.legend(loc="lower right",ncols=2,fontsize=9,frameon=False)
fig.savefig(here/"artifacts"/"recuperacion.png",dpi=160)
