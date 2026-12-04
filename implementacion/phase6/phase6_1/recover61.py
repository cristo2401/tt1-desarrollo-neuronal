"""Detach pupils, install real branches, then batch the 5.3 gradient over counterfactual twins."""
import numpy as np

from anatomy53 import CODES
from base61 import OUT, rng, unit
from cohort61 import cases, fidelity_inputs, problem_id, recovery_bank, repair_stream
from engram61 import GRID, Writer, arm_menu, decode, encode, fit_trace
from experiment import sha
from lesions import excise, read_student, validate_excision
from life53 import Learner
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import load_json, save_json
from organism import Action
from readers61 import bank
from sensors53 import ARITY, banks as old_banks
from base61 import npz

MENU = arm_menu()


def implant(pupil, w, tag, route_mask):
    """Occupy the single freed anatomical slot. Surviving branches remain readable even after parking."""
    for bit, h in enumerate(pupil.body.heads):
        new_id = h.serial
        if len(h.live) == h.capacity:
            if h.cold:
                raise ValueError("Repair would evict a surviving branch")
            victim = min(h.live, key=lambda s: (h.touched[s], s))
            action = Action("grow", new_id, victim, "park")
        else:
            action = Action("grow", new_id)
        assert action in h.actions()
        h.apply(action, tag, max(h.touched.values(), default=-1)+1)
        h.live[new_id] = np.asarray(w[bit], dtype=float).copy()
        for t in range(8):
            if (route_mask >> t) & 1:
                if t != tag and h.routes.get(t) is not None:
                    raise ValueError("Invalid structural blueprint would overwrite a surviving route")
                h.routes[t] = new_id
        h.check()


def prepare_twins(parent, student, row, fx):
    writer = Writer.before_lesion(parent, row["branch"], row["tag"], row["task"]//2)
    packets = []
    for method, budget in MENU:
        packets.append((b"", 0) if method in ("replay","replay_fit","scratch") else encode(writer, method, budget))
    original = parent.snapshot()
    excise(parent, row["branch"])
    assert parent.snapshot() == student
    validate_excision(original, student, row["branch"])
    n = len(MENU)
    shared, local = np.empty((n,2,8)), np.empty((n,2,8))
    rest = np.zeros((n,8,2,8))
    serves = np.zeros((n,8), dtype=bool)
    eval_tags = np.tile(row["tags"], (n,1))
    packet_matrix = np.zeros((n,132), dtype=np.uint8)
    lengths = np.zeros((n,2), dtype=np.int16)
    diagnostics = np.zeros((n,10))  # probe count, rank, eight singular values
    tag = row["tag"]
    for j, ((method, budget), (packet, useful)) in enumerate(zip(MENU, packets, strict=True)):
        model = Learner.restore(student)
        key = tag
        mask = 1 << key
        if packet:
            weights, mask = decode(packet, model)
            assert (mask >> tag) & 1 and len(packet) == budget + 4
            packet_matrix[j,:len(packet)] = np.frombuffer(packet, dtype="u1")
            lengths[j] = len(packet), useful
            count = packet[3]
            x = GRID[:count] if method == "grid" else writer.replay_x[writer.indices[:count]]
            if count:
                singular = np.linalg.svd(x, compute_uv=False)
                diagnostics[j,:2] = count, np.linalg.matrix_rank(x)
                diagnostics[j,2:2+len(singular)] = singular
        else:
            weights = np.zeros((2,8))
            if method == "scratch":
                model = Learner("paired", row["capacity"])
                key = 2*(row["task"]//2)
                mask = 1 << key
                eval_tags[j] = 2*(np.arange(8)//2)
            elif method == "replay_fit":
                xy = [(x,y) for x,y,t in model.rows if t == key]
                if xy:
                    x, y = map(np.asarray, zip(*xy))
                    common = np.stack([h.common for h in model.body.heads])
                    weights = fit_trace(x, y-x[:,1,None]-x@common.T, True)
        implant(model, weights, key, mask)
        for bit, head in enumerate(model.body.heads):
            source = head.routes[key]
            shared[j,bit] = head.common
            local[j,bit] = head.live[source]
            for t, link in head.routes.items():
                if link == source:
                    serves[j,t] = True
                elif link is not None:
                    rest[j,t,bit] = head.weights(link)
    original_model = Learner.restore(original)
    original_reads = np.array([original_model.readout(t) for t in row["tags"]])
    lesioned_reads = np.array([parent.readout(t) for t in row["tags"]])
    initial = shared+local
    diff = initial-original_reads[row["task"]]
    fidelity = np.sqrt(np.square(np.einsum("abf,nf->anb",diff,fx)).mean((1,2)))
    assert np.array_equal(initial[MENU.index(("direct",128))], original_reads[row["task"]])
    np.testing.assert_allclose(initial[MENU.index(("grid",128))], original_reads[row["task"]], rtol=0, atol=1e-12)
    return (shared, local, rest, serves, eval_tags), dict(before=original_reads, lesion=lesioned_reads,
                packets=packet_matrix, lengths=lengths, spectra=diagnostics, fidelity=fidelity)


def run_steps(init, rx, ry, tags, draws, batches, targets, scratch_index):
    common, local, rest, serves, eval_tags = init
    common, local = common.copy(), local.copy()
    n = len(common)
    rows = np.arange(n)[:,None]
    arrival = common+local
    hist = [arrival]
    def read_all():
        return common[:,None]+rest[rows,eval_tags]+serves[rows,eval_tags][:,:,None,None]*local[:,None]
    world = [read_all()]
    for s, (x,y) in enumerate(zip(batches, targets, strict=True)):
        xi = draws[s]
        r, label, rt = rx[xi], ry[xi], tags[xi]
        same = serves[:,rt]
        err = np.einsum("abf,nf->anb", common+local, x) + x[None,:,1,None] - y
        current = np.einsum("anb,nf->abf", err, x)
        rw = common[:,None]+rest[:,rt]+same[:,:,None,None]*local[:,None]
        replay_err = np.einsum("anbf,nf->anb", rw, r)+r[None,:,1,None]-label
        rg = np.einsum("anb,nf->abf",replay_err,r)
        rl = np.einsum("anb,an,nf->abf",replay_err,same,r)
        if scratch_index is not None:
            rg[scratch_index] = err[scratch_index,:8].T @ x[:8]
            rl[scratch_index] = rg[scratch_index]
        common -= (.09/24)*(current+rg)
        local -= (.36/24)*(current+rl)
        hist.append(common+local)
        if s in (3, 11):
            world.append(read_all())
    return np.stack(hist, axis=1), np.stack(world, axis=1)


def generate_case(panel, life, historical, case, data, public, fx):
    cid, row, original, student = case
    task = row["task"]
    assert canonical_sha256(student) == row["student_sha"] and canonical_sha256(original) == row["parent_sha"]
    init, arrays = prepare_twins(read_student(original), student, row, fx[task//2])
    x, labels, other, ids = repair_stream(panel, life, historical, task, row["moment"], data, public)
    pupil = read_student(student)
    rx, ry, tags = map(np.asarray, zip(*pupil.rows, strict=True))
    draws = rng("replay", panel, problem_id(life,historical), task, row["moment"]).integers(len(rx), size=(12,8))
    arity = ARITY[task//2]
    scratch = MENU.index(("scratch",0))
    curve, world = run_steps(init, rx, ry, tags, draws, x, CODES[arity][labels], scratch)
    novel, _ = run_steps(init, rx, ry, tags, draws, x, CODES[arity][other], scratch)
    assert np.array_equal(world[MENU.index(("direct",128)),0], arrays["before"])
    arrays.update(curve=curve, world=world, novel=novel, example_ids=ids)
    meta = {a:row[a] for a in ("task","capacity","moment","anchor_score","support_drop","norm","branch_replay","location")}
    return {"case":cid, **meta}, arrays


def trajectories(job):
    panel, life, historical = job
    group = "cal_trajectories" if historical else "trajectories"
    dest = unit(group,panel,life)
    tensor = dest.with_suffix(".npz")
    if dest.exists():
        if load_json(dest)["array_sha"] != sha(tensor):
            raise ValueError("Trajectory archive changed")
        return
    public = old_banks(panel,life,"public") if historical else bank(panel,life,"experience")
    data = recovery_bank(panel,life,historical)
    fx = fidelity_inputs(public,panel,life,historical)
    records, store = [], {}
    for case in cases(panel,life,historical):
        row, arrays = generate_case(panel,life,historical,case,data,public,fx)
        records.append(row)
        for k, v in arrays.items():
            store.setdefault(k, []).append(v)
    if not records:
        # Empty units are retained in coverage and sample-size accounting.
        store = {"empty": [np.array(0)]}
    npz(tensor, **{k:np.stack(v) for k,v in store.items()})
    save_json(dest, {"panel":panel, "life":life, "historical":historical, "cases":records,
                     "array_sha":sha(tensor), "arms":MENU})
