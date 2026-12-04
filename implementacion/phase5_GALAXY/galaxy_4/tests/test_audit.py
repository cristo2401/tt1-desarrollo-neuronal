import copy
import pytest
from galaxy4.analysis import choice, size_index, interval
from galaxy4.common import require_gate


def pool():
    return {'query':{'layout':'SET','block':'test'},
            'P':{'inner':{'accuracy':.8},'outer':{'B':{'accuracy':.7},'A':{'accuracy':.9}}},
            'candidates':[{'valid':True,'inner':.8,'outer_B':1.,'outer_A':1.,
                           'program':{'cost':{'resident_parameters':10}},'static':{}},
                          {'valid':True,'inner':.81,'outer_B':.6,'outer_A':.5,
                           'program':{'cost':{'resident_parameters':20}},'static':{}},
                          {'valid':False,'inner':None,'outer_B':None,'outer_A':None,
                           'program':None,'static':{}}]}


def test_tie_noop_without_using_outer():
    p=pool()
    assert choice(p,0)['choice']=='NOOP'
    assert choice(p,1)['choice']==1 # Outer worse does not change a legal inner decision.
    assert choice(p,2)['choice']=='NOOP'
    assert size_index(p)==1
    p['candidates'][1]['outer_B']=1.
    assert choice(p,1)['choice']==1


def test_resource_missing_is_not_zero():
    assert choice(pool(),0,'PARAM') is None


def test_repetitions_not_independent_blocks():
    p=pool()
    assert interval([.1,.1],[p,copy.deepcopy(p)])['blocks']==1


def test_real_negative_pilot_gate_blocks_escalation():
    from galaxy4.common import ART
    from neurodev_galaxy2.durability import load_json
    if not (ART/'pilot_analysis.json').exists():pytest.skip('pilot not run')
    if load_json(ART/'pilot_analysis.json')['gate']['passed']:pytest.skip('positive pilot')
    with pytest.raises(RuntimeError,match='no automatic escalation'):require_gate('pilot')


def test_cli_freeze_reuses_verified_original(monkeypatch,tmp_path,capsys):
    import json
    from galaxy4 import cli
    (tmp_path/'bridge_freeze.json').touch()
    monkeypatch.setattr(cli,'ART',tmp_path)
    monkeypatch.setattr(cli,'verify',lambda:{'files':{'original.py':'digest'}})
    def forbidden(*args,**kwargs):
        raise AssertionError('must not replace original freeze')
    monkeypatch.setattr(cli,'freeze',forbidden)
    monkeypatch.setattr('sys.argv',['galaxy4','freeze'])
    cli.main()
    assert json.loads(capsys.readouterr().out)=={'files':1}


def test_cli_status_is_read_only_and_omits_row_dump(monkeypatch,tmp_path,capsys):
    import json
    from galaxy4 import cli
    from neurodev_galaxy2.durability import save_json
    path=tmp_path/'pilot_analysis.json'
    save_json(path,{'gate':{'passed':False},'decisions':[{'x':1}],'method_candidates':{},'pools':96})
    original=path.read_bytes()
    monkeypatch.setattr(cli,'ART',tmp_path)
    monkeypatch.setattr('sys.argv',['galaxy4','status'])
    cli.main()
    assert json.loads(capsys.readouterr().out)=={'pilot_analysis':{'gate':{'passed':False},'pools':96}}
    assert path.read_bytes()==original
