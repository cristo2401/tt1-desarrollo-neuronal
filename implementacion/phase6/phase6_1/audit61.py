"""Verify actual packets, true excision, scalar native updates and judge scores independently."""
from collections import Counter
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import subprocess
import sys

import numpy as np

from anatomy53 import CODES
from base61 import ROOT, OUT, PANELS, rng, unit
from campaign_r8 import seal
from cohort61 import cases, recovery_bank, repair_stream, problem_id, novel_rule
from common53 import check
from engram61 import Writer, encode, decode
from lesions import read_student, validate_excision
from life53 import Learner, rules, balanced
from neurodev_galaxy2.durability import load_json, save_json
from readers61 import bank
from recover61 import MENU, implant
from refine61 import METHODS, read_packet, write_packet, file_for
from refine_data61 import R, JOBS
from sensors53 import ARITY


def audit_life(job):
    panel,life,extra = job
    current,public,judge = (bank(panel,life,r) for r in ("recovery","experience","judge"))
    mapping = rules(panel,problem_id(life,False))[0]
    counters = Counter()
    if extra:
        tr,sc = (file_for(k,panel,life,False) for k in ("trajectories","scores"))
        selection = load_json(R/"choice.json")
        selected = METHODS.index(selection["selected"])
        critical = sorted({0,1,2,selected,METHODS.index(selection["conventional"])})
    else:
        tr,sc = (unit(k,panel,life) for k in ("trajectories","scores"))
        selection = load_json(OUT/"choice.json")
        selected = selection["chosen"]
        critical = sorted({0,selected,selection["conventional"],MENU.index(("direct",128))})
    meta = load_json(tr)
    keys = {v["case"]:ix for ix,v in enumerate(meta["cases"])}
    with np.load(tr.with_suffix(".npz")) as tf, np.load(sc.with_suffix(".npz")) as sf:
        raw = {k:tf[k] for k in (("packets","curve","world") if extra else ("packets","lengths","curve","world","novel"))}
        score_a = sf["curve" if extra else "a"]
        score_d = None if extra else sf["d"]
        for key,row,parent,student in cases(panel,life,False):
            if extra and row["moment"]!="return":
                continue
            ix = keys[key]
            validate_excision(parent,student,row["branch"])
            task,tag = row["task"],row["tag"]
            k = task//2
            x, yc, yd, _ = repair_stream(panel,life,False,task,row["moment"],current,public)
            draw = rng("replay",panel,problem_id(life,False),task,row["moment"]).integers(48,size=(12,8))
            m = read_student(parent)
            writer = Writer.before_lesion(m,row["branch"],tag,k)
            received = []
            for j,ident in enumerate(METHODS if extra else MENU):
                if extra:
                    packet = write_packet(writer,ident)
                else:
                    name,b = ident
                    packet = b""
                    if name not in ("scratch","replay","replay_fit"):
                        packet,used = encode(writer,name,b)
                        assert tuple(raw["lengths"][ix,j]) == (len(packet),used)
                archived = raw["packets"][ix,j,:len(packet)].tobytes()
                assert archived == packet
                received.append(archived)
                counters["binary_packets_checked"] += bool(packet)
            for j in critical:
                for novel in ([False,True] if not extra and j in (0,selected) else [False]):
                    puppet = read_student(student)
                    w,mask = (read_packet(received[j],puppet) if received[j] else (np.zeros((2,8)),1<<tag))
                    implant(puppet,w,tag,mask)
                    labels = CODES[ARITY[k]][yd if novel else yc]
                    ex, _, native, _ = judge[k]
                    judge_y = (novel_rule(mapping,panel,problem_id(life,False),task) if novel else mapping[task])[native]
                    stored = raw["novel" if novel else "curve"][ix,j]
                    grade = (score_d if novel else score_a)[ix,j]
                    for step in range(13):
                        np.testing.assert_allclose(puppet.readout(tag),stored[step],rtol=0,atol=3e-12)
                        pred = puppet.body.prediction(tag,ex,ARITY[k])
                        # A BLAS accumulator can break an exact decision tie differently at machine precision.
                        acc = balanced(pred,judge_y,ARITY[k])
                        assert abs(acc-grade[step]) < 1e-12
                        counters["scalar_readouts_and_judge_scores"] += 1
                        if step < 12:
                            rows = [puppet.rows[z] for z in draw[step]]
                            rx,ry,rt = map(np.array,zip(*rows,strict=True))
                            puppet.body.update(tag,x[step],labels[step],rx,ry,rt,np.eye(16))
                            counters["native_two_head_updates"] += 1
                    if not novel:
                        expected = raw["world"][ix,j] if extra else raw["world"][ix,j,-1]
                        actual = [puppet.readout(t) for t in row["tags"]]
                        np.testing.assert_allclose(actual,expected,rtol=0,atol=3e-12)
                        counters["all_task_final_readouts"] += len(actual)
            counters["eligible_cases_checked"] += 1
    return dict(counters)


def audit():
    check(OUT/"analysis_seal.json")
    check(R/"summary_seal.json")
    subprocess.run([sys.executable,"-B",str(ROOT/"audit_readers61.py")],check=True)
    n = load_json(OUT/"choice.json")["n"]
    jobs = [(p,i,False) for i in range(n) for p in PANELS]+[(p,i,True) for p,i in JOBS]
    counted = Counter()
    with ProcessPoolExecutor(max_workers=10,mp_context=mp.get_context("fork")) as pool:
        for c in pool.map(audit_life,jobs):
            counted.update(c)
    report = {"counts":dict(counted),"readers":load_json(OUT/"reader_audit.json"),"checks":"passed"}
    path = OUT/"audit.json"
    if path.exists():
        assert load_json(path)==report
    else:
        save_json(path,report)
    seal(OUT/"audit_seal.json",[path,OUT/"reader_audit.json",OUT/"analysis_seal.json",R/"summary_seal.json",
         ROOT/"audit61.py",ROOT/"audit_readers61.py"])
    print("Auditoría independiente",dict(counted),flush=True)
