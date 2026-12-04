"""Prepara los escenarios supervisados multidominio sin cargar ningún test oficial."""

from __future__ import annotations

import argparse
from pathlib import Path

from neurodev_phase35.data.multidomain import SCENARIOS, prepare_scenario


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), required=True)
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        raise PermissionError("preparation requires --execute")
    project = args.project_dir.resolve()
    scenarios = SCENARIOS if args.scenario == "all" else (args.scenario,)
    for scenario in scenarios:
        path = prepare_scenario(project, scenario, seed=args.seed)
        print(f"prepared {scenario}: {path}")


if __name__ == "__main__":
    main()
