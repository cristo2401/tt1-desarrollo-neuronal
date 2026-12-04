"""Pairing, simulator control, judge-only ledger and exact episode checkpoints."""
from itertools import combinations_with_replacement
import numpy as np
from arena70 import Arena, RADIUS, key
from policies70 import NAMES, Player

PAIRS = tuple(combinations_with_replacement(range(len(NAMES)), 2))
SEAT_FIELDS = ("collected", "unique_cells", "north_steps", "south_steps", "north_food", "south_food",
               "approach_shared")
GAME_FIELDS = ("collisions", "swaps", "contested_food", "both_see_food", "nonzero_reward")


class Match:
    def __init__(self, layout, names, seeds, leg):
        if layout.walls.shape[0] != len(seeds) or len(names) != 2:
            raise ValueError("incompatible match batch")
        self.arena = Arena(layout)
        self.players = tuple(Player(name, [key("actor", int(s), name, seat, leg) for s in seeds])
                             for seat, name in enumerate(names))

    def actions(self):
        views = self.arena.observe()
        return np.column_stack([actor.choose(obs) for actor, obs in zip(self.players, views, strict=True)])

    def snapshot(self):
        return {"arena": self.arena.snapshot(), "players": [p.snapshot() for p in self.players]}

    @classmethod
    def restore(cls, snapshot):
        m = cls.__new__(cls)
        m.arena = Arena.restore(snapshot["arena"])
        m.players = tuple(Player.restore(p) for p in snapshot["players"])
        if len(m.players) != 2 or any(len(p.keys) != m.arena.batch for p in m.players):
            raise ValueError("incompatible player checkpoint")
        return m


def play(layout, seeds, names, leg):
    game = Match(layout, names, seeds, leg)
    arena = game.arena
    n, side, _ = layout.walls.shape
    rows = np.arange(n)
    rr, cc = np.indices((side, side))
    visits = np.zeros((n, 2, side, side), dtype=bool)
    visits[rows[:, None], [0, 1], arena.pos[..., 0], arena.pos[..., 1]] = True
    seat_stats = np.zeros((n, 2, len(SEAT_FIELDS)), dtype=np.int16)
    match_stats = np.zeros((n, len(GAME_FIELDS)), dtype=np.uint8)
    history = np.empty((n, arena.horizon), dtype=np.uint8)
    for t in range(arena.horizon):
        xy = arena.pos
        low, high = xy.max(axis=1) - RADIUS, xy.min(axis=1) + RADIUS
        shared = (arena.food & (rr >= low[:, 0, None, None]) & (rr <= high[:, 0, None, None]) &
                  (cc >= low[:, 1, None, None]) & (cc <= high[:, 1, None, None]))
        a = game.actions()
        history[:, t] = a[:, 0] + 4 * a[:, 1]
        move = arena.step(a)
        visits[rows[:, None], [0, 1], arena.pos[..., 0], arena.pos[..., 1]] = True
        north, south = arena.pos[..., 0] < side // 2, arena.pos[..., 0] > side // 2
        seat_stats[..., 2] += north
        seat_stats[..., 3] += south
        seat_stats[..., 4] += north * move.collected
        seat_stats[..., 5] += south * move.collected
        # Count executed approaches to the closest jointly visible pre-move resource.
        active = np.flatnonzero(shared.any(axis=(1, 2)))
        if len(active):
            for seat in (0, 1):
                def closest(pos):
                    dist = (np.abs(rr - pos[active, seat, 0, None, None]) +
                            np.abs(cc - pos[active, seat, 1, None, None]))
                    return np.where(shared[active], dist, side * 3).min(axis=(1, 2))
                seat_stats[active, seat, 6] += closest(arena.pos) < closest(xy)
        match_stats[:, 0] += move.collision
        match_stats[:, 1] += move.swap
        match_stats[:, 2] += move.contested_food
        match_stats[active, 3] += 1
        match_stats[:, 4] += move.reward[:, 0] != 0
    seat_stats[..., 0] = arena.scores
    seat_stats[..., 1] = visits.sum(axis=(2, 3))
    return history, seat_stats, match_stats
