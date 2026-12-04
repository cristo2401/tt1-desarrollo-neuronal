"""Ejecuta las suites científicas seleccionadas en intérpretes separados."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
IMPL = ROOT / "implementacion"
GALAXY = IMPL / "phase5_GALAXY"


@dataclass(frozen=True)
class Suite:
    name: str
    folder: Path
    target: str
    sources: tuple[Path, ...]


def suites(cuda):
    g1, g2 = GALAXY / "galaxy_1", GALAXY / "galaxy_2"
    core = g2 / "vendor/r2_core/neurodev_galaxy1_core-0.2.0-py3-none-any.whl"
    factory_sources = (core, g2 / "src")
    if cuda:
        return [
            Suite("galaxy1_cuda", g1, "tests/r2/test_runtime_backend.py::test_cuda_differential_smoke", (g1 / "src",)),
            Suite("galaxy2_cuda", g2, "tests/test_revision13.py::test_optimizer_checkpoint_resume_is_bit_exact[cuda]", factory_sources),
        ]
    sources = tuple(sorted(IMPL.glob("phase*/src")))
    phases = [p for p in sorted(IMPL.glob("phase*")) if (p / "tests").is_dir()]
    result = [Suite(p.name, p, "tests", (p / "src", p, *sources)) for p in phases]
    for family in ("galaxy_0", "galaxy_1"):
        p = GALAXY / family
        result.append(Suite(family, p, "tests", (p / "src", p, *sources)))
    result.append(Suite("galaxy_1_sellada", GALAXY / "galaxy_1_sealed", "test_sealed_expressivity.py", (g1 / "src", *sources)))
    result.append(Suite("galaxy_2", g2, "tests", factory_sources))
    for rev in ("r1_4", "r1_4_r2"):
        folder = g2 / "revisions" / rev
        result.append(Suite(f"galaxy_2_{rev}", g2, str(folder / "tests"), (folder, *factory_sources)))
    engine = tuple(IMPL / item for item in (ROOT / "organismo_actual/rutas_motor.txt").read_text().splitlines())
    arena = {
        "galaxy_5_3": (GALAXY / "galaxy_5/galaxy_5_3", "test53.py"),
        "phase6_0": (IMPL / "phase6/phase6_0", "test60.py"),
        "phase7_0": (IMPL / "phase7/phase7_0", "test70.py"),
        "phase7_1": (IMPL / "phase7/phase7_1", "test71.py"),
        "phase7_2_r4": (IMPL / "phase7/phase7_2_r4", "test_r4.py"),
        "phase8_0": (IMPL / "phase8/phase8_0", "test80.py"),
        "phase8_5": (IMPL / "phase8/phase8_5", "test85.py"),
        "phase8_5_r1_poda": (IMPL / "phase8/phase8_5_r1", "test_poda.py"),
        "phase8_5_r1_arena": (IMPL / "phase8/phase8_5_r1", "test_aprendiz_arena.py"),
    }
    result.extend(Suite(key, p, target, (p, *engine, *sources)) for key, (p, target) in arena.items())
    return result


def run(suite, output, cuda):
    environment = os.environ.copy()
    environment.update(PYTHONPATH=os.pathsep.join(str(p) for p in dict.fromkeys(suite.sources)),
                       PYTHONNOUSERSITE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                       MPLBACKEND="Agg", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    environment["PATH"] = str(Path(sys.executable).parent) + os.pathsep + environment["PATH"]
    if not cuda:
        environment["CUDA_VISIBLE_DEVICES"] = ""
    xml, log = output / f"{suite.name}.xml", output / f"{suite.name}.log"
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                 "--tb=short", "--junitxml", str(xml), suite.target],
                                cwd=suite.folder, env=environment, stdout=stream, stderr=subprocess.STDOUT)
    stats = dict.fromkeys(("tests", "failures", "errors", "skipped"), 0)
    skipped_names = set()
    if xml.exists():
        report = ElementTree.parse(xml)
        skipped_names = {case.get("name") for case in report.iter("testcase") if case.find("skipped") is not None}
        for group in report.iter("testsuite"):
            for field in stats:
                stats[field] += int(group.get(field, 0))
    passed = stats["tests"] - stats["errors"] - stats["failures"] - stats["skipped"]
    expected = {
        "galaxy_1": {"test_cuda_differential_smoke"},
        "galaxy_2": {"test_optimizer_checkpoint_resume_is_bit_exact[cuda]"},
    }.get(suite.name, set())
    success = result.returncode == 0 and stats["tests"] > 0 and skipped_names == expected
    note = "" if success else f" · revisar {log.name}"
    print(f"{suite.name:22} {passed:4} aprobadas · {stats['skipped']} omitidas{note}", flush=True)
    return passed, stats["skipped"], success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nombres", nargs="*", help="Nombres de suites. Por defecto corre todas las de la selección.")
    parser.add_argument("--listar", action="store_true")
    parser.add_argument("--cuda", action="store_true", help="Ejecuta las dos verificaciones específicas de CUDA.")
    args = parser.parse_args()
    available = {suite.name: suite for suite in suites(args.cuda)}
    if args.listar:
        print("\n".join(available))
        return 0
    unknown = set(args.nombres) - available.keys()
    if unknown:
        parser.error("Suites desconocidas: " + ", ".join(sorted(unknown)))
    if args.cuda:
        import torch
        if not torch.cuda.is_available():
            parser.error("PyTorch no detecta una GPU CUDA en este entorno.")
    selected = [available[key] for key in dict.fromkeys(args.nombres)] if args.nombres else list(available.values())
    parent = ROOT / "salidas/pruebas"
    parent.mkdir(exist_ok=True, parents=True)
    output = Path(mkdtemp(prefix="ejecucion-", dir=parent))
    print(f"Registros de esta ejecución en {output}", flush=True)
    with ThreadPoolExecutor(max_workers=1 if args.cuda else 3) as pool:
        results = list(pool.map(lambda suite: run(suite, output, args.cuda), selected))
    passed = sum(row[0] for row in results)
    skipped = sum(row[1] for row in results)
    failed_suites = sum(not row[2] for row in results)
    print(f"Total de {len(results)} suites · {passed} aprobadas · {skipped} omitidas · suites con fallo: {failed_suites}")
    return int(bool(failed_suites))


if __name__ == "__main__":
    raise SystemExit(main())
