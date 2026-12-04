"""Duelo de balizas. El examinador enumera toda la distribución de observaciones."""
import numpy as np
from banks80 import arrow_policy
from cues_r3 import sample
from learner71 import COMPASS

ORDER = (0, 1, 0, 2, 0, 1, 2, 0)
BLOCK = 48
CUES = 3


class Relay:
    def __init__(self, world_seed, variant):
        rng = np.random.default_rng(world_seed)
        centers = np.array([[.81,.09,.06,.04], [.09,.79,.08,.04], [.34,.08,.54,.04]])
        centers = centers[:, rng.permutation(4)]
        cue_shift = rng.permutation(3)
        self.cues = []
        for row in centers[cue_shift]:
            self.cues.append([tuple(row), tuple(.90*row + .10*np.roll(row, 1)),
                              tuple(.90*row + .10*np.roll(row, -1))])
        self.cues = [list(map(lambda cue: tuple(map(float, cue)), row)) for row in self.cues]
        self.x = np.zeros((16, 8))
        current, prior = np.arange(16) % 4, np.arange(16) // 4
        self.x[:, 0] = 1
        self.x[:, 2:6] = np.eye(4)[current]
        self.x[:, 6:] = COMPASS[prior]
        use_prior = np.array([0, 0, 1]) if variant == 0 else np.array([1, 1, 0])
        use_prior = use_prior[rng.permutation(3)]
        self.truth = np.stack([rng.permutation(4)[prior if flag else current] for flag in use_prior])

    def draw(self, rng, task):
        ix = rng.integers(16, size=40)
        cue = self.cues[task][int(rng.integers(CUES))]
        return cue, ix, rng.random(40), rng.random(40) < .55

    def practice(self, life, task, draw):
        cue, ix, u, rival = draw
        model = life.model(cue, training=True)
        x = self.x[ix]
        z, p = arrow_policy(model, x)
        a = sample(p, u)
        return dict(x=x, z=z, p=p, action=a, tag=np.full(40, model["tags"][0]),
                    signature=np.array(cue), reward=(a == self.truth[task, ix]).astype(np.int8)-rival)

    def scores(self, life):
        out = []
        for task, cues in enumerate(self.cues):
            total = 0.
            for cue in cues:
                model = life.model(cue)
                _, p = arrow_policy(model, self.x)
                total += p[np.arange(16), self.truth[task]].mean()
            out.append(float(100 * total / len(cues)))
        return out
