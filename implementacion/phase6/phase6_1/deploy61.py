"""Restore a portable R1 packet using only the detached pupil, its observable tag and the charged table."""
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np

from base61 import OUT, unit
from campaign_r8 import seal
from lesions import read_student
from neurodev_galaxy2.durability import load_json, save_json, fsync_directory
from recover61 import implant
from refine_data61 import R, IDS
from refine61 import METHODS, file_for


def restore_packet(student, packet, tag, table_bytes=b""):
    if len(packet) != 12 or packet[0] != 2 or packet[3] != 0 or not 0 <= tag < 8:
        raise ValueError("Expected a 12-byte v2 packet and an observable tag in 0..7")
    routes = packet[2]
    if not routes & (1 << tag):
        raise ValueError("The packet does not serve this context")
    pupil = read_student(student)
    if pupil.body.heads[0].routes.get(tag) is not None:
        raise ValueError("Target route is already occupied")
    codec = METHODS[packet[1]] if packet[1] < len(METHODS) else None
    index = np.frombuffer(packet[4:],dtype="u1")
    if codec == "product":
        if len(table_bytes) != 2048:
            raise ValueError("A full shared table of 256 pairs is required")
        w = np.frombuffer(table_bytes,dtype="<f4").reshape(256,2)[index].T.astype(float)
    elif codec in ("fixed1","fixed2"):
        if table_bytes:
            raise ValueError("Fixed grids require no stored table")
        bound = float(codec[-1])
        values = np.linspace(-bound,bound,16)
        w = np.stack([values[index&15],values[index>>4]])
    else:
        raise ValueError("Unsupported portable method")
    if not np.isfinite(w).all():
        raise ValueError("Nonfinite coefficients in table")
    implant(pupil,w,tag,routes)
    return pupil


def binary(path, value):
    if path.exists():
        if path.read_bytes() != value:
            raise ValueError(f"Existing artifact differs: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(value)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)
    fsync_directory(path.parent)


def demo():
    from common53 import check
    check(R/"summary_seal.json")
    group = OUT/"example"
    group.mkdir(parents=True,exist_ok=True)
    panel, life = "principal", min(IDS)
    # Deterministic public selection. The selection rule never uses a judge score.
    meta = load_json(file_for("trajectories",panel,life,False))
    row = meta["cases"][0]
    cid = row["case"]
    enrolled = load_json(unit("cohorts",panel,life))["cases"][cid]
    pupil = load_json(unit("students",panel,life))["students"][cid]
    save_json(group/"student.json",pupil)
    names = load_json(R/"choice.json")
    with np.load(R/"tables.npz") as learned:
        shared = learned["product"].astype("<f4").tobytes()
    binary(group/"product.f32",shared)
    with np.load(file_for("trajectories",panel,life,False,".npz")) as data:
        for role in ("selected","conventional"):
            name = names[role]
            j = METHODS.index(name)
            packet = data["packets"][0,j].tobytes()
            binary(group/f"{name}.bin",packet)
            model = restore_packet(load_json(group/"student.json"),(group/f"{name}.bin").read_bytes(),enrolled["tag"],
                                   (group/"product.f32").read_bytes() if name=="product" else b"")
            np.testing.assert_array_equal(model.readout(enrolled["tag"]),data["curve"][0,j,0])
    manifest = group/"manifest.json"
    save_json(manifest,{"case":cid,"panel":panel,"life":life,"tag":enrolled["tag"],"student_sha":enrolled["student_sha"],
                        "table_sha256":hashlib.sha256(shared).hexdigest(),"table_bytes":len(shared),
                        "packet_bytes":12,"learned":names["selected"],"conventional":names["conventional"]})
    seal(OUT/"example_seal.json",[R/"summary_seal.json",Path(__file__),*group.glob("*")])
    print("Paquetes portables verificados:",cid,"(12 bytes cada uno)",flush=True)
