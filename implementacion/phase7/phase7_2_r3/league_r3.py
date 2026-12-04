"""One uninterrupted life, periodic frozen opponents, and read-only examinations of past skills."""
from copy import deepcopy
from cues_r3 import anchor, context, exam, prof_hash, profile, read_branch, train_matches
from design_r3 import (ARMS, CUTS, HORIZON, TASKS, blockfile, case, digest, keys, load_json,
                       read_group, receipt, save_json, seed, sha, worker_lock, write_group)
from development_r1 import commit, proposal
from integration_r2 import IntegratedController
from player_r2 import Member, execute, observe


def newborn(panel, key):
    league, cap, _, member = key
    return Member(cap, seed(panel, league, member, "nacer"))


def educate(member, trace, episode):
    if episode == 4:
        return commit(member, trace, proposal(member, trace), "solo_ruta")
    member.practice(trace)
    return None


def record_measures(panel, key, member, view, ctx, row, seen, cut):
    for task in seen:
        name = TASKS[task]
        row["curves"][name].append(float(view.accuracy[task]))
        if cut in CUTS:
            row["exams"][name].append(exam(panel, key, view, row["block"], cut, task))
            if name in row["anchors"]:
                reading = read_branch(member, view, ctx, task, row["anchors"][name], seen, row["lineage"])
                row["branch"][name][str(cut)] = reading


def transaction(member, trace, ctx, seen, episode, arm, lineage, controller):
    review = proposal(member, trace)
    pre = profile(member, ctx)
    sensors, _ = observe(member, trace, review)
    choice = controller.choose(sensors) if arm == "integrado" else "reusar"
    ev = execute(member, trace, review, choice)
    post = profile(member, ctx)
    if choice in ("copia", "explorar"):
        lineage[str(ev["source"])] = ev["prior_source"] if choice == "copia" else None
    ev.update(episode=episode, sensors=sensors.tolist(),
              q_before={TASKS[t]:float(pre.accuracy[t]) for t in seen},
              q_after={TASKS[t]:float(post.accuracy[t]) for t in seen},
              source_before={TASKS[t]:int(pre.sources[t]) for t in seen},
              source_after={TASKS[t]:int(post.sources[t]) for t in seen})
    return ev


def simulate_block(panel, first, block, previous):
    ks = keys(first)
    if block and (previous is None or previous["block"] != block-1):
        raise ValueError("falta el bloque anterior")
    controller = IntegratedController.load()
    members, rows, contexts, history, task_ids = [], [], [], [], []
    for idx, key in enumerate(ks):
        league, cap, arm, member_id = key
        order = case(panel, league)["order"]
        seen = [TASKS.index(name) for name in dict.fromkeys(order[:block+1])]
        prev = previous["rows"][idx] if previous is not None else None
        m = Member.restore(prev["checkpoint"]) if prev is not None else newborn(panel, key)
        if m.age != block*HORIZON or (prev and prev["key"] != list(key)):
            raise ValueError("se interrumpió la vida")
        names = [TASKS[t] for t in seen]
        rows.append(dict(key=list(key), block=block, order="".join(order), task=order[block],
                         start_sha=digest(m.snapshot()), start_age=m.age, events=[], peers=[],
                         anchors=deepcopy(prev["anchors"]) if prev else {},
                         lineage=dict(prev["lineage"]) if prev else {},
                         curves={s:[] for s in names}, exams={s:[] for s in names},
                         branch={s:{} for s in names}, fresh_curve=[], fresh_exams={}))
        members.append(m)
        contexts.append(context(panel,league))
        history.append(seen)
        task_ids.append(TASKS.index(order[block]))

    fresh = [newborn(panel,key) for key in ks] if block >= 3 else []
    for cut in range(HORIZON+1):
        views = [profile(m,c) for m,c in zip(members,contexts,strict=True)]
        novices = [profile(m,contexts[i]) for i,m in enumerate(fresh)]
        for i,(key,m,v,ctx,row,seen,t) in enumerate(zip(ks,members,views,contexts,rows,history,task_ids,strict=True)):
            name = TASKS[t]
            if cut == HORIZON:
                if block == 0:
                    m.fix_reference()
                if name not in row["anchors"]:
                    row["anchors"][name] = anchor(m,v,t,block)
            record_measures(panel,key,m,v,ctx,row,seen,cut)
            if fresh:
                row["fresh_curve"].append(float(novices[i].accuracy[t]))
                if cut in (0,HORIZON):
                    row["fresh_exams"][str(cut)] = exam(panel,key,novices[i],block,cut,t)
        if cut == HORIZON:
            break
        if cut % 8 == 0:
            peers = [views[i^1] for i in range(len(views))]
            for r,v in zip(rows,peers,strict=True):
                r["peers"].append(prof_hash(v))
        traces = train_matches(panel,ks,views,peers,block,cut,task_ids)
        episode = cut+1
        for i,(m,trace,row) in enumerate(zip(members,traces,rows,strict=True)):
            if block == 0:
                ev = educate(m,trace,episode)
                if ev is not None:
                    row["education"] = ev
            elif (episode-4) % 16 == 0:
                row["events"].append(transaction(m,trace,contexts[i],history[i],episode,ks[i][2],row["lineage"],controller))
            else:
                m.practice(trace)
        if fresh:
            fresh_traces = train_matches(panel,ks,novices,peers,block,cut,task_ids)
            for novice,trace in zip(fresh,fresh_traces,strict=True):
                educate(novice,trace,episode)
    for m,row in zip(members,rows,strict=True):
        row["checkpoint"] = m.snapshot()
        row["end_sha"] = digest(row["checkpoint"])
    return dict(panel=panel,first=first,block=block,rows=rows)


def run_group(job):
    panel, first = job
    previous, parent_sha = None, None
    with worker_lock(blockfile(panel,first,0).parent/"grupo.lock"):
        for b in range(5):
            path = blockfile(panel,first,b)
            stamp = receipt(path)
            if stamp.exists():
                noted = load_json(stamp)
                h = sha(path)
                if noted != dict(panel=panel,first=first,block=b,parent=parent_sha,sha256=h):
                    raise ValueError(f"cadena inválida en {path}")
                previous = None
            else:
                if b and previous is None:
                    previous = read_group(blockfile(panel,first,b-1))
                previous = simulate_block(panel,first,b,previous)
                write_group(path,previous)
                h = sha(path)
                save_json(stamp,dict(panel=panel,first=first,block=b,parent=parent_sha,sha256=h),exclusive=True)
            parent_sha = h
    return parent_sha
