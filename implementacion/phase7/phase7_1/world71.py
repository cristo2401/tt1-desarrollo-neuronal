"""Public reader, opponent schedules and paired arenas. No judge identity enters the reader."""
from functools import lru_cache
from hashlib import sha256
import json
import numpy as np
from arena70 import Arena, Layout, Observation, FOOD, OPPONENT, WALL, NORTH_ZONE, SOUTH_ZONE
from policies70 import Player, draws, DIST, NEIGHBOR_X, NEIGHBOR_Y, OFFSETS, CENTER

HORIZON = 40
CUTS = (0, 4, 16, 32)
RETURN = (0, 4, 8, 16)
TERRAIN = "estandar"
HELD = ("alternante", "seguidor")
ROLES = ("A", "B", "C")
DIST_CENTER = np.abs(OFFSETS).sum(1)


def seed(*address):
    raw = json.dumps(["TT1/7.1", *address], separators=(",", ":")).encode()
    return int.from_bytes(sha256(raw).digest()[:8], "little")


def roster(panel, life):
    # Each block of eight pairs balances family, starting zone and spatial reversal.
    order = np.random.default_rng(seed(panel, "counterbalance", life // 8)).permutation(8)
    code = int(order[life % 8])
    second = "cauta" if panel == "puente" else "ronda"
    fa, fb = ("patrulla", second) if code & 1 else (second, "patrulla")
    north_a, north_b = bool(code & 2), bool(code & 4)
    def name(family, north):
        return family + ("_N" if north else "_S")
    return {k: v for k, v in zip(ROLES, (name(fa, north_a), name(fb, north_b), name(fb, not north_b)), strict=True)}


def view_seats(views, seats):
    a, b = views
    return Observation(np.where(seats[:, None, None], b.tiles, a.tiles), a.step, a.horizon,
                       np.where(seats, b.previous_action, a.previous_action), np.where(seats, b.reward, a.reward))


class PublicReader:
    """Four-step rolling reward and rival-location traces plus visible directional affordances."""
    def __init__(self, n):
        self.reward = np.zeros((4, n))
        self.rival_zone = np.zeros((4, n))
        self.counts = np.zeros((n, 4), dtype=np.int16)

    def read(self, obs):
        local = obs.tiles.reshape(len(obs.tiles), -1)
        food = (local & FOOD) != 0
        rival = (local & OPPONENT) != 0
        near = np.where(food, DIST_CENTER, 10).min(1)
        distance = np.where(food[:, None, :], DIST, 10).min(2)
        directed = np.clip(near[:, None] - distance, -1, 1)
        wall = (obs.tiles[:, NEIGHBOR_Y, NEIGHBOR_X] & WALL) != 0
        directed = np.where(wall, -1.5, directed)
        seen_n = (rival & ((local & NORTH_ZONE) != 0)).any(1)
        seen_s = (rival & ((local & SOUTH_ZONE) != 0)).any(1)
        visible = rival.any(1)
        category = np.where(seen_n, 0, np.where(seen_s, 1, np.where(visible, 2, 3)))
        self.counts[np.arange(len(local)), category] += 1
        self.reward[obs.step % 4] = obs.reward
        self.rival_zone[obs.step % 4] = seen_n.astype(float) - seen_s
        zone = ((local[:, CENTER] & NORTH_ZONE) != 0).astype(float) - ((local[:, CENTER] & SOUTH_ZONE) != 0)
        return np.column_stack((np.ones(len(local)), self.reward.mean(0), directed,
                                self.rival_zone.mean(0), zone))

    def signature(self):
        return self.counts / self.counts.sum(1, keepdims=True)


class Opponent:
    def __init__(self, name, keys):
        self.name = name
        base = "patrulla_" + name[-1] if name.startswith("ronda_") else name
        self.player = Player("patrulla_N" if name in HELD else base, keys)
        self.general = Player("recolector", keys) if name == "seguidor" else None

    def choose(self, obs):
        if self.name == "alternante":
            phase = (obs.step // 10 + self.player.keys % 2) % 2
            self.player.zone[:] = np.where(phase, SOUTH_ZONE, NORTH_ZONE)
        if self.name == "seguidor":
            base = self.general.choose(obs)
            local = obs.tiles.reshape(len(base), -1)
            rival = (local & OPPONENT) != 0
            dy = DIST[:, rival.argmax(1)].T
            legal = (obs.tiles[:, NEIGHBOR_Y, NEIGHBOR_X] & WALL) == 0
            priority = -dy + .15 * draws(self.player.keys, obs.step)[:, :4]
            chase = np.where(legal, priority, -np.inf).argmax(1)
            return np.where(rival.any(1) & ~((local & FOOD) != 0).any(1), chase, base)
        action = self.player.choose(obs)
        if self.name.startswith("ronda_"):
            # With no local resource in its zone, follow a lateral sweep oriented by its clock.
            tiles = obs.tiles.reshape(len(action), -1)
            wanted = ((tiles & FOOD) != 0) & ((tiles & self.player.zone[:, None]) != 0)
            in_zone = (tiles[:, CENTER] & self.player.zone) != 0
            sweep = np.where((obs.step // 5 + self.player.keys % 2) % 2, 1, 3)
            legal = (obs.tiles[:, NEIGHBOR_Y, NEIGHBOR_X] & WALL) == 0
            return np.where(in_zone & ~wanted.any(1) & legal[np.arange(len(action)), sweep], sweep, action)
        return action


@lru_cache(maxsize=128)
def scenarios(panel, life, stream, pairs, terrain=TERRAIN, start=0):
    keys = [seed(panel, life, "map", stream, i) for i in range(start, start+pairs)]
    layout = Layout.seeded(keys)
    if terrain == "pilares":
        # New center-row terrain never appears in 7.0. Pulses and starts are unaffected.
        walls = layout.walls.copy()
        walls[:, 4, [3, 5]] = True
        layout = Layout(walls, layout.starts, layout.pulses)
    elif terrain != TERRAIN:
        raise ValueError(terrain)
    return layout


def batch(panel, life, stream, pairs, *, episode=None, terrain=TERRAIN):
    if episode is None:
        ids = np.arange(pairs).repeat(2)
        seats = np.tile([0, 1], pairs)
        layout = scenarios(panel, life, stream, pairs, terrain).take(ids)
    else:
        ids = [episode // 2]
        seats = np.array([episode % 2])
        layout = scenarios(panel, life, stream, 1, terrain, int(ids[0]))
    keys = [np.array([seed(panel, life, who, stream, int(i), int(s)) for i, s in zip(ids, seats, strict=True)],
                     dtype=np.uint64) for who in ("policy", "opponent")]
    return Arena(layout), seats, *keys
