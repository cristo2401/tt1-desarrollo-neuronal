"""I/O-only amendment for numeric context identifiers returned by the frozen evaluator."""
from campaign_r8 import seal
from trajectory_r12 import EVAL_ARMS, decision_index, score as scientific_score, trajectory
from world_r12 import ART, ROOT


def score(*args,**kwargs):
    result = scientific_score(*args,**kwargs)
    final = result["final"]
    encoded = {str(k):v for k,v in final.items()}
    if len(encoded)!=len(final) or {int(k):v for k,v in encoded.items()}!=final:
        raise ValueError("context ID conversion lost information")
    return {**result,"final":encoded}


def validate_export():
    before = (ROOT/"campaign.py").read_text()
    import_line = "from trajectory_r12 import EVAL_ARMS, decision_index, score, trajectory"
    entry = 'if __name__=="__main__":\n    run()'
    if before.count(import_line)!=1 or before.count(entry)!=1:
        raise ValueError("ambiguous frozen export source")
    expected = before.replace(import_line,"from persistence_r12 import EVAL_ARMS, decision_index, score, trajectory, validate_export")
    expected = expected.replace(entry,'if __name__=="__main__":\n    validate_export()\n    run()')
    if expected!=(ROOT/"execute_r12.py").read_text():
        raise ValueError("unexpected differences between campaign versions")
    seal(ART/"export_amendment.json",[ROOT/s for s in ("EXPORT.md","campaign.py","trajectory_r12.py","execute_r12.py","persistence_r12.py")])
