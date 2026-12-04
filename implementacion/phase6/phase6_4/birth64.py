"""One-generation somatic transfer and a separate crossed controller experiment."""
from copy import copy
from dataclasses import replace
from functools import lru_cache
import joblib
import numpy as np
from base64tt import rng
from ecology62 import logits
from ecology63 import novel_maps,stream_spec
from ecology64 import Habitat,Record,finished,native_transfer
from engram61 import Writer
from life53 import Learner,balanced
from policy_r13 import PRIMARY
from recover61 import implant
from refine61 import write_packet,read_packet
from risk53 import policy,Risk
from sensors53 import ARITY

NAMES=("neutro","eng_elegido","eng_azar","eng_ultimo","som_elegido","som_ultimo","exacto")
GENES=(PRIMARY,"u_natural")
@lru_cache(maxsize=1)
def policies():
    base=policy();alt=copy(base.native)
    alt.models={**base.native.models,PRIMARY:base.native.models[GENES[1]]}
    hashes=[joblib.hash(base.native.models[c]["trees"]) for c in GENES]
    assert hashes[0]!=hashes[1]
    return (base,Risk(base.model,base.threshold,alt)),hashes

def archive(world,cap):
    parent=Learner("paired",cap);library=[[] for _ in range(4)]
    for cycle in range(3):
        for pos,k0 in enumerate(rng("parental life",world.panel,world.life,cycle).permutation(4)):
            k=int(k0);d=world.data["alumno",k]
            parent.encounter(world.visit("alumno",k,"parent cycle",cycle,pos),4*cycle+pos,"inferred",policy(),False)
            tag=parent.router.resolve(k,d.signature,False)
            route=parent.body.heads[0].routes.get(tag)
            if route is None:
                writer=Writer(np.zeros((2,8)),1<<tag,tag,k,np.empty((0,8)),np.empty((0,2)),np.empty(0,dtype=int))
            else:writer=Writer.before_lesion(parent,route,tag,k)
            childtag=2*k
            writer=replace(writer,tag=childtag,routes=1<<childtag)
            effective=world.weight(parent,"alumno",k)
            product=write_packet(writer,"product")
            soma=write_packet(replace(writer,local=effective),"fixed1")
            exact=bytes([3,0,1<<childtag,0])+effective.astype("<f8").tobytes()
            library[k].append((product,soma,exact))
    return library,parent.snapshot()

def newborn(world,k,cap,packet):
    m=Learner("paired",cap);d=world.data["alumno",k]
    t=m.router.resolve(k,d.signature,True)
    if packet==bytes(12):w,mask=np.zeros((2,8)),1<<t
    elif packet[0]==3:
        assert len(packet)==132
        w,mask=np.frombuffer(packet[4:],"<f8").reshape(2,8),packet[2]
    else:w,mask=read_packet(packet,m)
    assert mask==1<<t
    implant(m,w,t,mask)
    assert not m.rows and m.total==0 and np.array_equal(w,world.weight(m,"alumno",k))
    return m

def choose(world,k,cap,packets):
    d=world.data["alumno",k];ix=d.parts["selection"];labels=d.y[ix]
    scores=[]
    for j,packet in enumerate(packets):
        child=newborn(world,k,cap,packet)
        z=logits(world.weight(child,"alumno",k),d.x[ix],k)
        true=z[np.arange(len(ix)),labels]
        z_other=z.copy();z_other[np.arange(len(ix)),labels]=-np.inf
        scores.append((float(balanced(z.argmax(1),labels,ARITY[k])),float((true-z_other.max(1)).mean()),j))
    return max(scores)[2],scores

def generate(job):
    p,i=job
    if finished("traces",p,i):return
    record=Record(p,i);world=Habitat(p,i,birth=True)
    adns,hashes=policies();parents=[]
    for cap in (1,2):
        library,parent=archive(world,cap);parents.append(parent)
        reset=Learner("paired",cap).snapshot()
        assert reset["replay"]==[] and reset["router"]=={} and not reset["body"][0]["touched"]
        histories=[world.history("paired",cap,adn,initial=reset) for adn in adns]
        for k in range(4):
            maps=novel_maps(world,k);spec=stream_spec(world,k,cap,"lesionado")
            local,somatic,exact=zip(*library[k],strict=True)
            j,selection=choose(world,k,cap,local)
            u,soma_selection=choose(world,k,cap,somatic)
            random=int(rng("uniform homologous",p,i,k,cap).integers(3))
            packets=(bytes(12),local[j],local[random],local[-1],somatic[u],somatic[-1],exact[-1])
            curves=[];worlds=[];starts=[];memo={}
            for packet in packets:
                if packet not in memo:
                    child=newborn(world,k,cap,packet)
                    memo[packet]=(world.world_weights(child),*native_transfer(world,k,child.snapshot(),spec,maps,0)[:2])
                initial,novel,post=memo[packet]
                starts.append(initial);curves.append(novel);worlds.append(post)
            genotype=[];gene_post=[];gene_action=[]
            for (state,_),adn in zip(histories,adns,strict=True):
                cv,post,plans=native_transfer(world,k,state,spec,maps,8,adn)
                genotype.append(cv);gene_post.append(post);gene_action.append(plans)
            actions=[hist[1] for hist in histories];dom=world.data["alumno",k]
            record.add(dict(k=k,cap=cap,selected=j,somatic_selected=u,random=random,
                            selection=selection,soma_selection=soma_selection,n_selection=len(dom.parts["selection"]),
                            bytes=[len(b) for b in packets],gene_actions=actions,gene_D=gene_action),
                       dict(before=starts,D=curves,post=worlds,geneD=genotype,genePost=gene_post,
                            d_support=dom.lids[spec["d_support"]],d_bank=dom.lids[spec["d_bank"]],
                            d_current=dom.lids[spec["d_current"]]),
                       dict(library=[[x.hex() for x in triplet] for triplet in library[k]],transmitted=[x.hex() for x in packets]))
    # Deterministic common native initial state for the two controller arms, with no experience inherited.
    zero=Learner("paired",1)
    assert not zero.rows and not zero.router.prototypes
    np.testing.assert_array_equal(zero.readout(0),np.zeros((2,8)))
    record.save(tasks=world.tasks,maps=[novel_maps(world,k).tolist() for k in range(4)],
                genotypes=list(GENES),gene_hashes=hashes,parent_checkpoints=parents)
