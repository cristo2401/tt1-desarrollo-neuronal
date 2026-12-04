import numpy as np
from access_r4 import Cards,FEATURES,Option,apply,distance,docking_slot,features,options,serving,visible_cue
from cues_r3 import context,profile
from design_r4 import case,world,TASKS,digest,seed
from league_r3 import newborn
from organism import Action
from policy_r4 import ranked_choice


def stocked():
    panel=world("prueba");ctx=context(panel,0)
    m=newborn(panel,(0,2,"r3",0))
    sig=ctx[0]
    m.router.resolve(0,sig[0],True)
    tag=m.router.resolve(0,sig[1],True)
    for bit,h in enumerate(m.body.heads):
        h.apply(Action("grow",1),tag,1)
        h.live[1]=np.arange(8,dtype=float)+.2+bit
        h.apply(Action("grow",2,1,"park"),tag,2)
    m.router.prototypes[tag]=sig[2].copy()
    m.tag=tag;m.guard_source=2
    return m,ctx

def test_public_cue_extracts_from_every_direction_and_assignment():
    for i in range(32):
        sig,enc,_=context(world("prueba"),i)
        for t in range(3):
            for x in enc[t]:
                np.testing.assert_equal(visible_cue(x),sig[t])
    assert seed(world("principal"),0,"practica",0,0)!=seed("principal",0,"practica",0,0)

def test_wake_stores_the_exact_victim_without_losing_the_survivor_or_taking_a_gradient():
    parent,ctx=stocked()
    cue=ctx[0][1]
    men=options(parent,cue,"reusar",None)
    assert [o.victim for o in men[1:]]==[0,2]
    initial=digest(parent.snapshot())
    for op in men[1:]:
        m=parent.clone()
        apply(m,cue,op)
        assert m.age==parent.age and m.memory==parent.memory and len(m.router.prototypes)==2
        for old,h in zip(parent.body.heads,m.body.heads,strict=True):
            assert h.live[1].tobytes()==old.cold[1]
            assert h.cold=={op.victim:old.live[op.victim].tobytes()}
            np.testing.assert_equal(h.common,old.common)
            survivor=next(s for s in old.live if s!=op.victim)
            np.testing.assert_equal(h.live[survivor],old.live[survivor])
            assert h.routes[op.slot]==1 and h.serial==old.serial
        assert serving(m,cue)[1]==1
    assert digest(parent.snapshot())==initial

def test_deployed_features_do_not_read_cold_coefficients_or_rewards_of_unknown_games():
    m,ctx=stocked()
    cards=Cards();cue=ctx[0][1]
    op=options(m,cue,"reusar",None)[1]
    before=features(m,cards,cue,op,True)
    for h in m.body.heads:
        h.cold[1]=np.linspace(-10,30,8).tobytes()
    assert features(m,cards,cue,op,True)==before and len(before)==len(FEATURES)
    assert cards.snapshot()=={"rows":{},"last":None}

def test_cards_are_bounded_follow_physical_ids_and_survive_serialization():
    m,ctx=stocked()
    cards=Cards()
    for n,t in enumerate((0,0,1,2)):
        tr=dict(x=ctx[1][t],tag=[0]*4,p=np.full((4,4),.25),reward=np.array([0,1,-1,0]))
        m.age=n
        cards.learn(m,tr)
    assert len(cards.rows[0])==2
    assert Cards(cards.snapshot()).snapshot()==cards.snapshot()
    c=1. if cards.rows[0][0]["positive"]>.5 else 0.
    assert c==0 and cards.rows[0][0]["n"]==2
    cards.rows[100]=[]
    cards.clean(m)
    assert 100 not in cards.rows

def test_controls_differ_only_in_permitted_actions_and_timing():
    menu=[Option("reusar"),Option("explorar",3,0,0),Option("reactivar",1,0,0),Option("reactivar",1,2,1)]
    y=np.array([[0,0,0,0,0],[-4,-4,-1,-1,0],[90,80,-80,-80,80],[80,80,0,0,0]],float)
    assert ranked_choice("selectivo",menu,y,True,"equilibrio")==3
    assert ranked_choice("sin_reactivar",menu,y,True,"equilibrio")==0
    y[3]=[-2,-1,-1,-1,4]
    assert ranked_choice("selectivo",menu,y,True,"proteccion")==0
    assert ranked_choice("siempre",menu,y,False,"proteccion") in (2,3)
    assert ranked_choice("siempre_cambio",menu,y,True,"proteccion") in (2,3)
    assert ranked_choice("siempre_cambio",menu,y,False,"proteccion")==0

def test_initial_organism_has_no_legal_wake():
    panel=world("prueba")
    m=newborn(panel,(0,2,"selectivo",0))
    cue=context(panel,0)[0][0]
    assert options(m,cue,"reusar",None)==[Option("reusar")]

def test_deployment_entry_is_idempotent_and_does_not_accept_duplicate_games():
    import pytest
    from controller_r4 import AccessController
    from cues_r3 import train_matches
    from design_r4 import OUT
    if not (OUT/"politica_congelada.json").exists():
        pytest.skip("prueba de despliegue posterior a congelar el selector")
    panel=world("prueba");key=(0,2,"selectivo",0);ctx=context(panel,0)
    agent=AccessController(newborn(panel,key))
    assert agent.begin(ctx[1][0,0]).kind=="reusar"
    assert agent.begin(ctx[1][0,3]) is None
    with pytest.raises(ValueError):
        agent.begin(ctx[1][1,0])
    v=profile(agent.member,ctx)
    trace=train_matches(panel,[key],[v],[v],0,0,[0])[0]
    restored=AccessController.restore(agent.snapshot())
    for a in (agent,restored):
        a.finish(trace)
        with pytest.raises(ValueError):
            a.finish(trace)
    assert digest(agent.snapshot())==digest(restored.snapshot()) and agent.member.age==1
