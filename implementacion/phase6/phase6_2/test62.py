"""Regression tests for teaching counterfactuals, public alignment and signed choices."""
import inspect
import numpy as np
from base62 import OUT, ROOT, rng
from ecology62 import World, assign, entropy, probabilities
from life53 import Learner
from neurodev_galaxy2.durability import load_json
from teach62 import Lesson, select_rows, smooth_distribution, withdraw
from stats62 import values_by_life

def test_selection_preserves_class_counts_and_uniqueness():
    for arity in (2,3,4):
        y=np.arange(24)%arity
        gain=np.linspace(-1,1,24)
        take=select_rows(y,gain)
        assert len(set(take))==16 and np.array_equal(y[take],y[:16])
        assert gain[take].sum()>gain[:16].sum()
        np.testing.assert_array_equal(select_rows(y,np.ones(24)),np.arange(16))

def test_teacher_free_entropy_and_semantic_permutation():
    y=np.array([0,1,2,3])
    p=smooth_distribution(y,4,.7)
    np.testing.assert_allclose(entropy(p),.7,atol=2e-12)
    np.testing.assert_allclose(p.sum(1),1)
    assert np.array_equal(p.argmax(1),y)
    assert np.all(np.roll(p,1,axis=1).argmax(1)!=y)
    np.testing.assert_allclose(entropy(np.roll(p,1,axis=1)),entropy(p))

def test_equal_stratum_weight_and_empty_lives():
    rows=[dict(life=0,status="nuevo",v=1),dict(life=0,status="lesionado",v=0),
          dict(life=0,status="lesionado",v=0),dict(life=1,status="nuevo",v=-1)]
    np.testing.assert_allclose(values_by_life(rows,lambda c:c["v"],True),[.5])
    np.testing.assert_allclose(values_by_life(rows,lambda c:c["v"],False),[.5,-1])

def test_mentor_withdrawal_api_only_takes_ordinary_learner_and_native_visits():
    assert list(inspect.signature(withdraw).parameters)==["snapshot","world","visits"]
    w=World("piloto",0)
    initial,_=w.pupil(0,2,"alumno")
    s=Lesson(w,0,2,"nuevo",.65,.7)
    before=Learner.restore(initial)
    no_mentor=s.teach(initial,None,"uniform","hard")
    assert before.snapshot()==initial and no_mentor["snap"]["total"]==192
    ends,final,events=withdraw(no_mentor["snap"],w,s.visits)
    assert len(events)==4 and final["total"]==192+4*192 and ends.shape==(5,4,2,8)

def test_empty_donor_pool_stays_in_intention_to_treat():
    w=World("piloto",0)
    init,_=w.pupil(0,1,"alumno")
    d=w.data["alumno",0];n=len(d.parts["match"])
    donors=[dict(qual=.10,match_pred=np.zeros(n,dtype=int)) for _ in range(4)]
    assignment=assign(w,0,1,"nuevo",Learner.restore(init),donors)
    assert assignment["random"] is None and assignment["pair"]==[] and assignment["rule"] is None

def test_probability_temperature_and_panel_choice():
    z=np.array([[3.,1.,-2.,0.]])
    assert entropy(probabilities(z,.35))<entropy(probabilities(z,1.5))
    cfg=load_json(OUT/"choice.json")
    assert cfg["n"]==next(n for n in (24,32,40,48,64) if cfg["power"][str(n)]>=.80)
    assert cfg["temperature"]==cfg["grid"][int(np.argmin(cfg["nll_grid"]))]

def test_short_lesson_preserves_32_unique_labels_and_stops_after_two_updates():
    w=World("piloto",0)
    initial,_=w.pupil(1,2,"alumno")
    s=Lesson(w,1,2,"nuevo",.65,None)
    s.pool=s.pool[:2];s.draw=s.draw[:2];s.retain=s.retain[:32]
    lesson=s.teach(initial,None,"uniform","hard")
    assert len(lesson["curve"])==3
    assert lesson["snap"]["total"]==len(lesson["snap"]["replay"])==32
    assert len(np.unique(np.take_along_axis(s.pool,lesson["order"],axis=1)))==32

def test_active_self_selection_does_not_require_teacher_predictions():
    from ecology62 import logits
    w=World("piloto",0)
    k=3;d=w.data["alumno",k]
    initial,_=w.pupil(k,1,"alumno")
    s=Lesson(w,k,1,"nuevo",.65,None)
    s.pool=s.pool[:2];s.draw=s.draw[:2];s.retain=s.retain[:32]
    autonomous=s.teach(initial,{"lesson_logits":np.zeros((len(d.ly),4))},"adaptive","hard")
    for t,ix in enumerate(s.pool):
        q=probabilities(logits(autonomous["curve"][t],d.lx[ix],k),.65)
        expected=select_rows(d.ly[ix],1-q[np.arange(len(ix)),d.ly[ix]])
        np.testing.assert_array_equal(autonomous["order"][t],expected)
