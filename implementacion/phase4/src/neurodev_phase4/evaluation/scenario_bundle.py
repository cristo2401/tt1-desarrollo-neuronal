"""Common random numbers con streams independientes por subsistema."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from typing import Any

from neurodev_phase4.evaluation.task_families import TaskFamily, TaskPartition


@dataclass(frozen=True, slots=True)
class RNGStreams:
    birth: int
    data: int
    replay: int
    structure: int
    mutation: int
    environment: int


@dataclass(frozen=True, slots=True)
class Scenario:
    scenario_id: str
    task_family_id: str
    partition: TaskPartition
    replica_index: int
    task_order_seed: int
    streams: RNGStreams


@dataclass(frozen=True, slots=True)
class ScenarioBundle:
    bundle_id: str
    generation: int
    scenarios: tuple[Scenario, ...]

    @property
    def bundle_hash(self) -> str:
        payload = {
            "bundle_id": self.bundle_id,
            "generation": self.generation,
            "scenarios": [asdict(scenario) for scenario in self.scenarios],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(canonical).hexdigest()


class ScenarioSchedule:
    def __init__(self, seed: int) -> None:
        self.seed = seed
        self._rng = random.Random(seed)
        self.created: list[ScenarioBundle] = []

    def create(
        self, generation: int, family: TaskFamily, replicas: int
    ) -> ScenarioBundle:
        if replicas <= 0:
            raise ValueError("scenario replicas must be positive")
        scenarios = tuple(
            Scenario(
                scenario_id=f"scenario-g{generation:03d}-r{replica:02d}",
                task_family_id=family.family_id,
                partition=family.partition,
                replica_index=replica,
                task_order_seed=self._rng.randrange(2**31),
                streams=RNGStreams(*(self._rng.randrange(2**31) for _ in range(6))),
            )
            for replica in range(replicas)
        )
        bundle = ScenarioBundle(
            f"bundle-{family.partition.value.lower()}-g{generation:03d}",
            generation,
            scenarios,
        )
        self.created.append(bundle)
        return bundle

    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "rng_state": self._rng.getstate(),
            "created": [
                {
                    "bundle_id": bundle.bundle_id,
                    "generation": bundle.generation,
                    "scenarios": [
                        {
                            "scenario_id": scenario.scenario_id,
                            "task_family_id": scenario.task_family_id,
                            "partition": scenario.partition.value,
                            "replica_index": scenario.replica_index,
                            "task_order_seed": scenario.task_order_seed,
                            "streams": asdict(scenario.streams),
                        }
                        for scenario in bundle.scenarios
                    ],
                }
                for bundle in self.created
            ],
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        if int(payload["seed"]) != self.seed:
            raise ValueError("scenario schedule seed mismatch")
        self._rng.setstate(payload["rng_state"])
        self.created = [
            ScenarioBundle(
                str(bundle["bundle_id"]),
                int(bundle["generation"]),
                tuple(
                    Scenario(
                        scenario_id=str(item["scenario_id"]),
                        task_family_id=str(item["task_family_id"]),
                        partition=TaskPartition(item["partition"]),
                        replica_index=int(item["replica_index"]),
                        task_order_seed=int(item["task_order_seed"]),
                        streams=RNGStreams(**item["streams"]),
                    )
                    for item in bundle["scenarios"]
                ),
            )
            for bundle in payload["created"]
        ]
