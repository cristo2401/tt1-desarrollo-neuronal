"""Predeclared map-cluster bootstrap. Paired seats and all strategies stay together."""
import numpy as np
from arena70 import HORIZON, key
from matches70 import PAIRS, SEAT_FIELDS, GAME_FIELDS
from policies70 import NAMES
from storage70 import OUT, blocks, load_json, save_json, seal, check

DRAWS = 10000


def estimates(series, panel):
    names = list(series)
    samples = np.stack([series[k] for k in names], axis=1).astype(np.float64)
    n = len(samples)
    rng = np.random.default_rng(key("bootstrap por escenario", panel))
    means = np.empty((DRAWS, len(names)))
    for j in range(0, DRAWS, 200):
        draws = rng.integers(n, size=(200, n), dtype=np.int32) + np.arange(200)[:, None] * n
        counts = np.bincount(draws.ravel(), minlength=200*n).reshape(200, n)
        means[j:j + 200] = (counts / n) @ samples
    bounds = np.quantile(means, [.025, .975], axis=0)
    return {name: dict(mean=float(samples[:, j].mean()), ci=bounds[:, j].tolist(), maps=n)
            for j, name in enumerate(names)}


def read_ledgers(panel, version):
    seats, games = [], []
    for path in blocks(panel, version):
        with np.load(path, allow_pickle=False) as f:
            seats.append(f["seat_stats"])
            games.append(f["game_stats"])
    return np.concatenate(seats, axis=1), np.concatenate(games, axis=1)


def summarize(panel, version):
    stats, games = read_ledgers(panel, version)
    k, n, legs, seats, _ = stats.shape
    assert (k, legs, seats) == (len(PAIRS), 2, 2)
    points = stats[..., 0]
    left = (np.sign(points[..., 0] - points[..., 1]) + 1) / 2
    west, east = left[:, :, 0], 1 - left[:, :, 1]
    score = (west + east) / 2
    ds = west - east
    def against(actor, rival):
        a, b = NAMES.index(actor), NAMES.index(rival)
        if a == b:
            return np.full(n, .5)
        s = score[PAIRS.index(tuple(sorted((a, b))))]
        return s if a < b else 1 - s
    series = dict(seat=ds.mean(0), collector_advantage=2*against("recolector", "azar") - 1,
                  collector_margin=against("recolector", "azar") - .5)
    cells = {}
    for j, (a, b) in enumerate(PAIRS):
        name = f"{NAMES[a]}|{NAMES[b]}"
        series["seat:" + name] = ds[j]
        series["score:" + name] = against(NAMES[a], NAMES[b])
        oriented = np.stack((west[j], east[j]))
        outcomes = np.concatenate([oriented.ravel(), (1-oriented).ravel()]) if a == b else oriented.ravel()
        cells[name] = dict(episodes=2*n, perspectives=len(outcomes), wins=int((outcomes == 1).sum()),
                           ties=int((outcomes == .5).sum()), losses=int((outcomes == 0).sum()),
                           no_food_games=int((points[j].sum(axis=-1) == 0).sum()))
    for side, opposite in (("N", "S"), ("S", "N")):
        rival = "patrulla_" + side
        series["response_vs_" + side] = against("cauta_" + opposite, rival) - against("cauta_" + side, rival)
        series["room_vs_" + side] = against("cauta_" + opposite, rival) - against("azar", rival)
        subset = [j for j, pair in enumerate(PAIRS) if NAMES.index(rival) in pair]
        series["reward_vs_" + side] = games[subset, :, :, GAME_FIELDS.index("nonzero_reward")].mean((0, 2)) / HORIZON
        series["shared_vs_" + side] = (games[subset, :, :, GAME_FIELDS.index("both_see_food")] > 0).mean((0, 2))
    e = estimates(series, panel)
    flagged = [name for name in cells if abs(e["seat:" + name]["mean"]) > .02
               and np.prod(e["seat:" + name]["ci"]) > 0]
    decisions = dict(seat_equivalent=e["seat"]["ci"][0] > -.02 and e["seat"]["ci"][1] < .02,
                     collector=e["collector_advantage"]["mean"] >= .10 and e["collector_advantage"]["ci"][0] > 0,
                     crossover=all(e["response_vs_" + s]["ci"][0] > 0 for s in ("N", "S")),
                     headroom=all(e["room_vs_" + s]["mean"] >= .10 and e["reward_vs_" + s]["mean"] >= .05
                                  and e["shared_vs_" + s]["mean"] >= .10 for s in ("N", "S")))
    players = {}
    for i, name in enumerate(NAMES):
        observations = []
        shared = []
        for j, pair in enumerate(PAIRS):
            for index, participant in enumerate(pair):
                if participant == i:
                    observations.extend([stats[j, :, 0, index], stats[j, :, 1, 1-index]])
                    shared.extend([games[j, :, 0, GAME_FIELDS.index("both_see_food")],
                                   games[j, :, 1, GAME_FIELDS.index("both_see_food")]])
        values = np.concatenate(observations)
        names = dict(zip(SEAT_FIELDS, values.mean(0).tolist(), strict=True))
        names["approach_rate_given_shared"] = float(values[:, SEAT_FIELDS.index("approach_shared")].sum() /
                                                     max(1, np.concatenate(shared).sum()))
        players[name] = names
    return dict(panel=panel, maps=n, episodes=k*n*2, steps=k*n*2*HORIZON, estimates=e, decisions=decisions,
                inspected_seat_exceptions=flagged, cells=cells, players=players,
                game_means=dict(zip(GAME_FIELDS, games.mean((0, 1, 2)).tolist(), strict=True)),
                draws=float((left == .5).mean()), zero_food=float((points.sum(-1) == 0).mean()),
                cpu=load_json(OUT/"partidas"/version/panel/"coste.json"))


def analyze(panel, version, parent):
    home = OUT / "partidas" / version / panel
    path, end = home/"resultados.json", home/"resultados_sello.json"
    if end.exists():
        check(end)
        return path
    result = summarize(panel, version)
    save_json(path, result)
    seal(end, [path, parent, home/"sello.json"])
    return path
