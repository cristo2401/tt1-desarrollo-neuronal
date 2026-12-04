"""Reproduce all stages from the existing TT1 data and R13, including on a clean 5.3 output directory."""
from campaign_r8 import seal
from common53 import ART,ROOT,PANELS,check
from neurodev_galaxy2.durability import load_json,save_json
from sensors53 import DATA,DOMAINS,encode_all
from sensor_entry53 import enable
from risk53 import run as risk
from campaign53 import run as campaign
from verify53 import run as audit
from mechanisms53 import run as mechanisms
from figure53 import draw


def register_sensors(directory):
    # The adaptive-mean CUDA correction is registered before instantiating the first new reader.
    seal(directory/"design.json",[ROOT/s for s in ("PROTOCOL.md","sensors53.py","common53.py","run.sh")]+
         [DATA/d/"manifest.json" for d in DOMAINS])


def run():
    risk()
    register_sensors(ART/"sensors")
    enable()
    encode_all(private=False)
    campaign()
    audit()
    mechanisms()
    output=ROOT/"analysis"
    sealed=output/"closure_seal.json"
    if sealed.exists():
        check(sealed)
        return
    draw()
    evidence=load_json(ART/"summary.json")
    record=output/"closure.json"
    save_json(record,dict(phase="Phase 5 ampliada / GALAXY.5",experiment_complete=True,
              superior_growth=evidence["superiority"],risk_veto_confirmed=evidence["risk"],
              frozen_accuracy_change={p:evidence["panels"][p]["modes"]["inferred"]["contrasts"]["fixed"]["retention"] for p in PANELS},
              recovery_examples_change={p:evidence["panels"][p]["modes"]["inferred"]["recovery"]["paired"]["continued_minus_scratch"]["examples"] for p in PANELS}))
    seal(sealed,[record,ART/"complete.json",output/"verified.json",output/"mechanisms_seal.json",output/"phase5_3.png",
                 ROOT/"run_phase53.py",ROOT/"figure53.py",ROOT/"RESULTS.md",ROOT.parent.parent/"CIERRE_PHASE_5.md"])
    check(sealed)


if __name__=="__main__":
    run()
