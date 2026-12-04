"""Scripted players. Their only environmental input is their own public observation."""
import numpy as np
from arena70 import DELTA, FOOD, NORTH, NORTH_ZONE, OPPONENT, RADIUS, SOUTH, SOUTH_ZONE, WALL, WINDOW_OFFSETS

NAMES = ("azar", "recolector", "patrulla_N", "patrulla_S", "reactivo", "cauta_N", "cauta_S")
LABELS = ("Azar", "Recolector", "Patrulla N", "Patrulla S", "Reactivo", "Cauta N", "Cauta S")
OFFSETS = WINDOW_OFFSETS.reshape(2, -1).T
# Distances from the cell reached by each action to every cell of the observed window.
DIST = np.abs(DELTA[:, None, :] - OFFSETS[None, :, :]).sum(2).astype(np.int8)
NEIGHBOR_Y, NEIGHBOR_X = (DELTA + RADIUS).T
HORIZONTAL = np.array([0., 1., 0., 1.])
CENTER = len(OFFSETS) // 2


def draws(keys, tick):
    """Counter-addressed SplitMix64 draws. Batch order and early interruption are immaterial."""
    ctr = np.arange(8, dtype=np.uint64) + np.uint64(8 * tick + 1)
    z = keys[:, None] + np.uint64(0x9E3779B97F4A7C15) * ctr
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    return ((z ^ (z >> 31)) >> 11).astype(np.float64) / 2**53


class Player:
    def __init__(self, name, keys):
        if name not in NAMES:
            raise ValueError("unknown scripted player")
        self.name = name
        self.keys = np.asarray(keys, dtype=np.uint64).copy()
        if self.keys.ndim != 1:
            raise ValueError("one random stream per player")
        self.zone = np.full(len(self.keys), SOUTH_ZONE if name.endswith("_S") else NORTH_ZONE, np.uint8)
        if name == "reactivo":
            self.zone[:] = np.where(self.keys % 2, NORTH_ZONE, SOUTH_ZONE)
        self.next_switch = np.zeros(len(self.keys), dtype=int)

    def choose(self, obs):
        n = len(self.keys)
        local = obs.tiles.reshape(n, -1)
        noise = draws(self.keys, obs.step)
        legal = (obs.tiles[:, NEIGHBOR_Y, NEIGHBOR_X] & WALL) == 0
        if not legal.any(axis=1).all():
            raise ValueError("unreachable isolated square")
        if self.name == "azar":
            return np.where(legal, noise[:, :4], -np.inf).argmax(axis=1)
        rival = (local & OPPONENT) != 0
        food = (local & FOOD) != 0
        food[:, CENTER] = False
        any_rival = rival.any(axis=1)
        visible_zone = (local & self.zone[:, None]) != 0
        if self.name == "reactivo":
            switch = (rival & visible_zone).any(1) & (obs.step >= self.next_switch)
            self.zone[switch] = np.where(self.zone[switch] == NORTH_ZONE, SOUTH_ZONE, NORTH_ZONE)
            self.next_switch[switch] = obs.step + 9
            visible_zone = (local & self.zone[:, None]) != 0
        straight = (np.arange(4)[None] == obs.previous_action[:, None]).astype(float)
        wander = .6 * straight
        if self.name != "recolector":
            food &= visible_zone
            goal = np.where(self.zone == NORTH_ZONE, NORTH, SOUTH)
            vertical = (goal[:, None] == np.arange(4)[None]).astype(float)
            wander = np.where(visible_zone[:, CENTER, None], HORIZONTAL + .45 * straight,
                              2 * vertical + .75 * HORIZONTAL + .35 * straight)
        distance = np.where(food[:, None], DIST, 20).min(axis=2)
        scores = np.where(food.any(1)[:, None], -distance.astype(float), wander)
        if self.name.startswith("cauta"):
            # All four policies can see the same visitor. These two give it space when close.
            distance_to_rival = DIST[:, rival.argmax(axis=1)].T
            scores -= np.where(any_rival[:, None], 1.65 * np.maximum(3 - distance_to_rival, 0), 0.)
        scores += .35 * noise[:, :4]
        explore = noise[:, 4] < (.085 if self.name == "recolector" else .045)
        scores = np.where(explore[:, None], noise[:, :4], scores)
        return np.where(legal, scores, -np.inf).argmax(axis=1)

    def snapshot(self):
        return {"name": self.name, "keys": self.keys.tolist(), "zones": self.zone.tolist(),
                "next_switch": self.next_switch.tolist()}

    @classmethod
    def restore(cls, record):
        player = cls(record["name"], record["keys"])
        player.zone[:] = record["zones"]
        player.next_switch[:] = record["next_switch"]
        return player
