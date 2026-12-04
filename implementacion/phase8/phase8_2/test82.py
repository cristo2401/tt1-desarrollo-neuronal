import numpy as np
import pytest
from arena72 import freeze, referee
from base72 import digest, load_json, sha
from birth80 import Child, MARGIN, RATE
from design_r2 import read_group
from design82 import (DONOR, EXTERIOR, FIELDS, METHODS, PREV, SIZE, World, breed, founding_bank, genesis,
                      judges, rank, source)
from judge82 import public_set, score_duels
from league82 import adversaries, match_donor
from motor82 import Unit, deck, inputs, life_block, births, run_lives
from retorno_r4 import NoWake


def test_founders_paired_with_independent_donors_and_sides():
    hashes=lambda p,s,m:[g.genome_hash for g in genesis(p,s,m)]
    for m in METHODS:
        if m!="tasa_fija":
            assert hashes(2,1,m)==hashes(2,1,"reciente")
    assert hashes(2,0,"reciente")!=hashes(2,1,"reciente")!=hashes(2,1,DONOR)
    assert len(set(hashes(2,0,"tasa_fija")))==1
    assert all((g.values[RATE],g.values[MARGIN])==(-1.,0.) for g in genesis(2,0,"tasa_fija"))


def test_selection_uses_performance_or_rate_and_retention():
    genes=genesis(3,0,"reciente")
    scores=np.zeros((SIZE,len(FIELDS)))
    scores[:,1]=np.arange(SIZE)
    scores[:,5]=60
    scores[-1,5]=39
    assert rank(3,0,"reciente",0,genes,scores)[:2]==[6,5]
    x=rank(3,0,"por_tasa",0,genes,scores)
    assert x==rank(3,0,"por_tasa",0,genes,-scores)
    assert [genes[j].values[RATE] for j in x]==sorted(g.values[RATE] for g in genes)


def entry(name,val):
    return dict(id=name,model=name,sha=digest(name),ajuste=[val]*3,control=[val]*3)


def test_feedback_archive_and_one_way_donor(monkeypatch):
    import league82
    initial=[[entry(f"b{s}{i}",i) for i in range(2)] for s in (0,1)]
    monkeypatch.setattr(league82,"founders",lambda pod:initial)
    def chosen(pod,method,g,s):
        return [entry(f"{method}/{g}/{s}/{i}",80-i*25) for i in range(2)]
    monkeypatch.setattr(league82,"chosen",chosen)
    pool=[entry(f"d{i}",v) for i,v in enumerate([13,18,25,33,55,58,80,99])]
    monkeypatch.setattr(league82,"history",lambda p,m,g:dict(sides=[dict(views=pool),dict(views=pool)]))
    peers=lambda m,g:[o["id"] for o in adversaries(0,m,g,0)[0][:2]]
    assert peers("reciente",2)==["reciente/1/1/0","reciente/1/1/1"]
    assert peers(DONOR,2)==[f"{DONOR}/1/1/0",f"{DONOR}/1/1/1"]
    assert peers("fijo",2)==peers("reciente",0)
    assert peers("donante",2)==["d6","d4"]
    hist,log=adversaries(0,"diversa",2,0)
    assert hist[1]["id"] in log["available"] and max(log["distances"])==log["diversity"]


def test_donor_matching_does_not_read_the_validation_profile():
    target=[entry("a",50),entry("b",60)]
    pool=[entry(str(i),x) for i,x in enumerate((49,51,61,72))]
    first=[x["id"] for x in match_donor(target,pool)]
    for i,x in enumerate(pool):
        x["control"]=[300*i]*3
    assert [x["id"] for x in match_donor(target,pool)]==first and len(set(first))==2


def test_clean_inheritance_from_mature_parents():
    folder=PREV/"artifacts/exterior_a/l000/w0o0"
    names=load_json(folder/"resumen.json")["index"]
    rows=read_group(folder/"b4.json.gz")["rows"]
    parents=[(i,Child.rehydrate(rows[names["ref/"+name]]["checkpoint"])) for i,name in enumerate(("fundador","lenta"))]
    genes,links=breed(0,0,"reciente",0,parents)
    assert genes==breed(0,0,"reciente",0,list(reversed(parents)))[0]
    assert sorted([r["parent"] for r in links])==[0]*4+[1]*4
    assert sum(g["birth_operation"]=="TRANSMISION" for g in genes)==2
    assert all(g["parent_ids"]==(parents[l["parent"]][1].genome.genome_id,) for g,l in zip(genes,links,strict=True))


def test_public_judges_and_randomness():
    assert set(judges())==set(EXTERIOR) and len({digest(v) for v in judges().values()})==6
    w=World("implementacion",0,0,0,0)
    other=World("exterior_prueba",0,0,0,0)
    b,c=inputs(w.address(),"practica",0,0,0,4,judges()["externa_0"])
    assert len(b)==len(c)==8 and np.allclose(np.sum(c,axis=1),1.)
    checked=deck(w.address(),"practica/observacion",0,0,0,4)
    assert {t.world for t in b}.isdisjoint(t.world for t in checked)
    assert w.birth()!=other.birth() and all(b[i].world==b[i+1].world for i in range(0,8,2))


def test_full_life_and_orphan_resume(tmp_path):
    w=World("prueba_reanudacion",1,0,0,1)
    gene=genesis(1,0,"reciente")[0]
    u=Unit(w,[gene,gene],["plastico","plastico"],public_set(0))
    expected=run_lives(tmp_path,[u],"tecnica")
    first=read_group(tmp_path/"b0.json.gz")
    assert expected["rows"][0]==expected["rows"][1]
    assert first["rows"][0]["end"]==first["rows"][1]["end"]
    old=sha(tmp_path/"b4.json.gz")
    (tmp_path/"resumen.json").unlink()
    (tmp_path/"b4.recibo.json").unlink()
    again=run_lives(tmp_path,[u],"tecnica")
    assert sha(tmp_path/"b4.json.gz")==old and again["rows"]==expected["rows"]
    with pytest.raises(ValueError,match="cadena"):
        run_lives(tmp_path,[u],"distinto")


def test_duel_witness_can_be_scored_independently():
    a,b=founding_bank(4,0)[0]["model"],founding_bank(4,1)[1]["model"]
    batch=deck("test_duelo","examen",0,-1,0,4)
    r=score_duels([a,b],[b,a],batch)
    for tape,margins in zip(r["tapes"],r["margins"],strict=True):
        arr=np.frombuffer(bytes.fromhex(tape),dtype=np.uint8).reshape(len(batch),40)
        assert np.array_equal(referee(arr,batch),margins)


def test_directed_cycles_require_support_across_independent_pairs(monkeypatch):
    import stats82
    monkeypatch.setattr(stats82,"NODES",(("a",0),("b",0),("c",0)))
    game=[[0],[1],[-1],[-1],[0],[1],[1],[-1],[0]]
    monkeypatch.setattr(stats82,"read_group",lambda path:dict(before=dict(margins=game),after=dict(margins=[[0]]*9)))
    result=stats82.cross_effects()["phases"]
    assert result["before"]["cycles"]==[[0,1,2]] and result["after"]["cycles"]==[]
    assert np.array_equal(np.diag(result["before"]["mean"]),[50]*3)
