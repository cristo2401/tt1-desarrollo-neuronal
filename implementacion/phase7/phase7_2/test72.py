import numpy as np
import pytest
from base72 import unit,seed,digest,newborn,save_json,load_json,worker_lock
from arena72 import Ticket,freeze,play,referee,tickets
from learner71 import Life
from league72 import schedule,league_block,checkpoint
from world71 import seed as past_seed
from game71 import play as historic


def test_bracket_and_fifo():
    samples=np.zeros(8,int)
    for i in range(40):
        for b in range(12):
            sch=schedule("test",i,b,0)
            assert len(sch)==8 and sum(old for old,_ in sch)==4
            assert sch[::2]==sch[1::2]
            for old,k in sch:
                assert k==b if not old or not b else max(0,b-8)<=k<b
                if b==11 and old:
                    samples[b-1-k]+=1
    assert (samples>0).all()


def test_match_matches_historical_entry():
    m=newborn(1,105)
    m.body.heads[0].common[:]=np.arange(8)*.08
    t=[Ticket(past_seed("test",1,"map","p",i),s,past_seed("test",1,"policy","p",i,s),
              past_seed("test",1,"opponent","p",i,s)) for i in range(4) for s in (0,1)]
    pred,tape=play([freeze(m)]*8,["alternante"]*8,t,tape=True)
    assert np.array_equal(pred,historic(m,"alternante","test",1,"p",4))
    assert np.array_equal(referee(tape,t),pred)
    _,_,tr=play([freeze(m)],["alternante"],t[:1],record=True)
    ref=historic(m,"alternante","test",1,"p",1,episode=0)
    for k in ref:
        np.testing.assert_allclose(tr[0][k],ref[k],rtol=0,atol=1e-14)


def test_heterogeneous_batches_mirrored_seats():
    p,t=freeze(newborn(1,1)),tickets("test",0,"juez",2)
    q=freeze(newborn(2,2))
    a,b=[p,"recolector",q,"patrulla_N"],[q,p,"cauta_S","azar"]
    total,tape=play(a,b,t,tape=True)
    rev,both=play(a[::-1],b[::-1],t[::-1],tape=True)
    assert np.array_equal(tape,both[::-1]) and np.array_equal(total,rev[::-1])
    for j in range(len(t)):
        s,h=play(a[j:j+1],b[j:j+1],t[j:j+1],tape=True)
        np.testing.assert_array_equal(h[0],tape[j])
    assert np.array_equal(referee(tape,t),total)


def test_archive_is_read_only_and_stage_restart():
    m=[newborn(j+1,22+j) for j in (0,1)]
    state=[x.snapshot() for x in m]
    hist={0:[freeze(x) for x in m]}
    fingerprint=digest(hist)
    a=league_block("test",0,"din_archivo",0,state,hist)
    b=league_block("test",0,"din_reciente",0,state,hist)
    assert a["games"]==b["games"] and a["states"]==b["states"] and digest(hist)==fingerprint
    hist[1]=a["views"]
    c=league_block("test",0,"din_archivo",1,a["states"],hist)
    d=league_block("test",0,"din_archivo",1,[Life.restore(s).snapshot() for s in a["states"]],hist)
    assert c["games"]==d["games"] and c["states"]==d["states"]


def test_no_protected_policy_at_training_interface():
    p=freeze(newborn(1,0))
    with pytest.raises(ValueError,match="reservado"):
        play([p],["privado/0"],tickets("test",0,"seguro",1)[:1])


def test_payload_and_duplicate_worker(tmp_path):
    path=tmp_path/"b.json"
    save_json(path,dict(checkpoint=[1,2]))
    with worker_lock(tmp_path/"b.lock"),pytest.raises(RuntimeError):
        with worker_lock(tmp_path/"b.lock"):
            pass
    old=path.read_bytes()
    (tmp_path/".pending").write_bytes(b"parcial")
    assert path.read_bytes()==old and load_json(path)["checkpoint"]==[1,2]
    path.write_bytes(old.replace(b"[1,2]",b"[1,3]"))
    with pytest.raises((ValueError,RuntimeError)):
        load_json(path)


def test_separate_world_scopes():
    owners=[seed(p,0,"mapa",s,0) for p in ("piloto","precision","principal","replica","referencias")
            for s in ("liga_0","examen_normal","practica_B0","juez_readaptacion")]
    assert len(owners)==len(set(owners))
