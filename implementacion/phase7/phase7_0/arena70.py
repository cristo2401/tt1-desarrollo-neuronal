"""MorphoArena 7.0. Simultaneous, batched, partially observed resource races."""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np

SIZE, HORIZON, RADIUS = 9, 40, 2
VERSION = "morphoarena-1v1-v1"
NORTH, EAST, SOUTH, WEST = range(4)
DELTA = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)], dtype=np.int16)
REFLECT_ACTION = np.array([NORTH, WEST, SOUTH, EAST], dtype=np.int8)
WALL, FOOD, OPPONENT, NORTH_ZONE, SOUTH_ZONE = 1, 2, 4, 8, 16
WINDOW_OFFSETS = np.indices((2 * RADIUS + 1,) * 2, dtype=np.int16) - RADIUS


def key(*address):
    encoded = json.dumps(["TT1/7.0", *address], separators=(",", ":")).encode()
    return int.from_bytes(sha256(encoded).digest()[:8], "little")


def zone_map(size):
    """Two visibly marked bands. The center row is common ground."""
    rows = np.arange(size)[:, None]
    marks = np.where(rows < size // 2, NORTH_ZONE, np.where(rows > size // 2, SOUTH_ZONE, 0))
    return np.broadcast_to(marks, (size, size)).astype(np.uint8)


@dataclass
class Layout:
    walls: np.ndarray       # (world, row, col)
    starts: np.ndarray      # (world, seat, row/col)
    pulses: np.ndarray      # (time, world, row, col), including the initial placement

    def __post_init__(self):
        if self.walls.ndim != 3:
            raise ValueError("walls must be a batch of square boards")
        n, size, width = self.walls.shape
        if n < 1 or size != width or size < 3 or self.walls.dtype != bool:
            raise ValueError("invalid arena dimensions or terrain")
        if self.pulses.ndim != 4 or self.pulses.shape[1:] != self.walls.shape or len(self.pulses) < 2:
            raise ValueError("invalid spawn schedule")
        if self.pulses.dtype != bool or (self.pulses & self.walls[None]).any():
            raise ValueError("invalid resource location")
        if self.starts.shape != (n, 2, 2) or self.starts.dtype.kind not in "iu":
            raise ValueError("expected two integer positions")
        if (self.starts < 0).any() or (self.starts >= size).any():
            raise ValueError("starting position outside board")
        if (self.starts[:, 0] == self.starts[:, 1]).all(1).any():
            raise ValueError("players must start on different squares")
        if self.walls[np.arange(n)[:, None], self.starts[..., 0], self.starts[..., 1]].any():
            raise ValueError("starting position on wall")

    @classmethod
    def seeded(cls, seeds):
        if not len(seeds):
            raise ValueError("empty seed batch")
        n = len(seeds)
        walls = np.zeros((n, SIZE, SIZE), dtype=bool)
        starts = np.empty((n, 2, 2), dtype=np.int16)
        pulses = np.zeros((HORIZON + 1, n, SIZE, SIZE), dtype=bool)
        for i, seed in enumerate(seeds):
            terrain = np.random.default_rng(key("terrain", int(seed)))
            food = np.random.default_rng(key("resources", int(seed)))
            y, x = int(terrain.integers(3, 6)), int(terrain.integers(1, 3))
            starts[i] = [(y, x), (y, SIZE - 1 - x)]
            # Interior posts are separated by a floor square, leaving both zones connected.
            sites = [(r, c) for r in (1, 3, 5, 7) for c in (1, 3) if (r, c) != (y, x)]
            for j in terrain.permutation(len(sites))[:terrain.integers(1, 5)]:
                row, col = sites[j]
                walls[i, row, [col, SIZE - 1 - col]] = True
            for center in (2, 6):
                sites = [(r, c) for r in range(center - 1, center + 2) for c in (2, 3, 4)
                         if (r, c) != (y, x) and not walls[i, r, c]]
                ticks = [0, 0]
                tick = int(food.integers(2, 6))
                while tick < HORIZON:
                    ticks.append(tick)
                    tick += int(food.integers(3, 7))
                for tick in ticks:
                    r, c = sites[food.integers(len(sites))]
                    pulses[tick, i, r, [c, SIZE - 1 - c]] = True
        return cls(walls, starts, pulses)

    def take(self, indices):
        return Layout(self.walls[indices], self.starts[indices], self.pulses[:, indices])

    def mirrored(self):
        pos = self.starts[:, ::-1].copy()
        pos[..., 1] = self.walls.shape[1] - 1 - pos[..., 1]
        return Layout(self.walls[:, :, ::-1].copy(), pos, self.pulses[..., ::-1].copy())

    def pack(self):
        return {"shape": list(self.pulses.shape), "walls": np.packbits(self.walls).tobytes().hex(),
                "pulses": np.packbits(self.pulses).tobytes().hex(), "starts": self.starts.tolist()}

    @classmethod
    def unpack(cls, source):
        time, n, size, width = source["shape"]
        def flags(name, shape):
            count = int(np.prod(shape))
            raw = bytes.fromhex(source[name])
            if len(raw) != (count + 7) // 8:
                raise ValueError("checkpoint bit count mismatch")
            return np.unpackbits(np.frombuffer(raw, dtype=np.uint8), count=count).astype(bool).reshape(shape)
        return cls(flags("walls", (n, size, width)), np.array(source["starts"], dtype=np.int16),
                   flags("pulses", (time, n, size, width)))


@dataclass(frozen=True)
class Observation:
    """The complete actor interface. Arrays are independent of the referee and the other seat."""
    tiles: np.ndarray
    step: int
    horizon: int
    previous_action: np.ndarray
    reward: np.ndarray


@dataclass(frozen=True)
class Move:
    collected: np.ndarray
    reward: np.ndarray
    collision: np.ndarray
    swap: np.ndarray
    contested_food: np.ndarray


class Arena:
    def __init__(self, layout):
        self.layout = layout
        self.batch, self.size, _ = layout.walls.shape
        self.horizon = len(layout.pulses) - 1
        self.pos = layout.starts.copy()
        self.food = layout.pulses[0].copy()
        self.scores = np.zeros((self.batch, 2), dtype=np.int32)
        self.last_action = np.full((self.batch, 2), -1, dtype=np.int8)
        self.reward = np.zeros((self.batch, 2), dtype=np.int8)
        self.step_index = 0
        self._rows = np.arange(self.batch)
        self._terrain = np.where(layout.walls, WALL, zone_map(self.size)[None]).astype(np.uint8)

    @property
    def done(self):
        return self.step_index == self.horizon

    def observe(self):
        # Padding presents board edges exactly like impassable terrain.
        board = self._terrain | (self.food.astype(np.uint8) * FOOD)
        canvas = np.pad(board, ((0, 0), (RADIUS, RADIUS), (RADIUS, RADIUS)), constant_values=WALL)
        offsets = WINDOW_OFFSETS + RADIUS
        local = canvas[self._rows[:, None, None, None],
                       self.pos[..., 0, None, None] + offsets[0],
                       self.pos[..., 1, None, None] + offsets[1]]
        views = []
        for seat in (0, 1):
            delta = self.pos[:, 1 - seat] - self.pos[:, seat]
            visible = (np.abs(delta) <= RADIUS).all(axis=1)
            dy, dx = delta[visible].T + RADIUS
            local[self._rows[visible], seat, dy, dx] |= OPPONENT
            views.append(Observation(local[:, seat].copy(), self.step_index, self.horizon,
                                     self.last_action[:, seat].copy(), self.reward[:, seat].copy()))
        return tuple(views)

    def step(self, actions):
        """Apply a joint action from the same instant. Move contains referee diagnostics."""
        if self.done:
            raise RuntimeError("episode ended")
        a = np.asarray(actions)
        if a.shape != (self.batch, 2) or a.dtype.kind not in "iu" or (a < 0).any() or (a >= 4).any():
            raise ValueError("one cardinal action per player and world is required")
        target = self.pos + DELTA[a]
        within = ((target >= 0) & (target < self.size)).all(axis=2)
        safe = target.clip(0, self.size - 1)
        blocked = self.layout.walls[self._rows[:, None], safe[..., 0], safe[..., 1]]
        desired = np.where((within & ~blocked)[..., None], target, self.pos)
        collision = (desired[:, 0] == desired[:, 1]).all(axis=1)
        swap = (desired == self.pos[:, ::-1]).all(axis=(1, 2))
        contested = collision & self.food[self._rows, desired[:, 0, 0], desired[:, 0, 1]]
        self.pos = np.where((collision | swap)[:, None, None], self.pos, desired)
        locations = (self._rows[:, None], self.pos[..., 0], self.pos[..., 1])
        collected = self.food[locations].astype(np.int8)
        self.food[locations] = False
        self.scores += collected
        self.reward = collected - collected[:, ::-1]
        self.last_action = a.astype(np.int8, copy=True)
        self.step_index += 1
        self.food |= self.layout.pulses[self.step_index]
        return Move(collected, self.reward.copy(), collision, swap, contested)

    def snapshot(self):
        return {"version": VERSION, "layout": self.layout.pack(), "tick": self.step_index,
                "positions": self.pos.tolist(), "scores": self.scores.tolist(), "food": self.food.tolist(),
                "actions": self.last_action.tolist(), "reward": self.reward.tolist()}

    @classmethod
    def restore(cls, state):
        if state["version"] != VERSION:
            raise ValueError("incompatible arena checkpoint")
        m = cls(Layout.unpack(state["layout"]))
        m.step_index = int(state["tick"])
        if not 0 <= m.step_index <= m.horizon:
            raise ValueError("invalid clock")
        for attr, name in (("pos", "positions"), ("scores", "scores"), ("food", "food"),
                           ("last_action", "actions"), ("reward", "reward")):
            existing = getattr(m, attr)
            value = np.asarray(state[name], dtype=existing.dtype)
            if value.shape != existing.shape:
                raise ValueError("invalid checkpoint shape")
            setattr(m, attr, value)
        return m
