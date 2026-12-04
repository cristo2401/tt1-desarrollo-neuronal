import json, os, subprocess, sys, time
from pathlib import Path
from .common import ROOT, BASE, ART, TECH, put, settings, verify, file_sha256


def sources():
    code = """
import json,sys
from pathlib import Path
from galaxy51 import worker, factory, training, experiment, learning
base=Path.cwd().parent.parent
print(json.dumps(sorted({str(Path(m.__file__)) for m in tuple(sys.modules.values())
 if getattr(m,'__file__',None) and str(m.__file__).startswith(str(base))
 and str(m.__file__).endswith('.py') and Path(m.__file__).is_file()})))
"""
    r = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    result = {Path(p) for p in json.loads(r.stdout)}
    if any(
        "/tests/" in str(p) or "/audit_only/" in str(p) or p.name.startswith("audit")
        for p in result
    ):
        raise RuntimeError("forbidden worker import")
    return result


def command(args):
    cmd = [
        "bwrap",
        "--unshare-net",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind",
        "/lib",
        "/lib",
        "--ro-bind",
        "/lib64",
        "/lib64",
        "--ro-bind",
        "/etc/ld.so.cache",
        "/etc/ld.so.cache",
        "--proc",
        "/proc",
        "--dev-bind",
        "/dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        sys.prefix,
        sys.prefix,
    ]
    wheel = next(p for p in os.environ["PYTHONPATH"].split(":") if p.endswith(".whl"))
    for p in sorted(sources() | {Path(wheel)}):
        cmd += ["--ro-bind", str(p), str(p)]
    ART.mkdir(parents=True, exist_ok=True)
    return cmd + [
        "--bind",
        str(ART),
        str(ART),
        "--chdir",
        str(ROOT),
        "--setenv",
        "GALAXY51_ISOLATED",
        "1",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--setenv",
        "PYTHONNOUSERSITE",
        "1",
        "--setenv",
        "PYTHONPATH",
        os.environ["PYTHONPATH"],
        sys.executable,
        *args,
    ]


def audit():
    forbidden = [
        BASE / "galaxy_4_6_r3/artifacts",
        ROOT.parent / "galaxy_5_0/artifacts",
        BASE / "galaxy_1_sealed",
        ROOT / "tests",
        ROOT / "auditor_artifacts",
        ROOT / "src/galaxy51/audit.py",
    ]
    code = """
import pathlib,json,importlib.util
from galaxy51 import worker
from neurodev_galaxy2.r2_api import CORE_WHEEL_ACTIVE
assert CORE_WHEEL_ACTIVE
assert importlib.util.find_spec('neurodev_galaxy1') is None
for p in PATHS: assert not pathlib.Path(p).exists(),p
print(json.dumps({'passed':True,'core_only':True,'network_unshared':True}))
""".replace("PATHS", repr([str(p) for p in forbidden]))
    r = subprocess.run(
        command(["-c", code]), text=True, capture_output=True, check=True
    )
    return put(
        TECH / "isolation.json",
        {**json.loads(r.stdout), "forbidden": [str(p) for p in forbidden]},
    )


def freeze():
    files = (
        sources()
        | set((ROOT / "src").rglob("*.py"))
        | {ROOT / "PROTOCOL.md", ROOT / "env.sh", ROOT / "PLAN.md"}
    )
    wheel = next(p for p in os.environ["PYTHONPATH"].split(":") if p.endswith(".whl"))
    files.add(Path(wheel))
    return put(
        ART / "freeze.json",
        dict(
            settings=settings(),
            created_unix=time.time(),
            files={str(p): file_sha256(p) for p in sorted(files)},
        ),
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["audit", "freeze", "run"])
    a = ap.parse_args()
    if a.action == "audit":
        print(audit())
    elif a.action == "freeze":
        print(freeze())
    else:
        verify()
        subprocess.run(command(["-m", "galaxy51.worker"]), check=True)
