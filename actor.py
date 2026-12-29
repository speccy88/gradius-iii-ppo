"""Shared forward pass for parallel rollouts and strict greedy evaluation."""

import math
import numpy as np
from game import game_over, DIR, B, Y, A, observe, score, died, hud

INPUT = 128
HIDDEN = 64
HEADS = (9, 2, 2, 2)


# Time is measured since selection of this expert. It is available to a player
# and does not depend on simulator internals or later frames.
def timecode(t):
    return [
        f(2 * math.pi * t / p)
        for p in [256, 128, 80, 48, 28, 20, 14, 9]
        for f in (math.sin, math.cos)
    ]


TIMES = np.asarray([timecode(t) for t in range(4096)], dtype=np.float32)


def obs(g, prev, t):
    return np.concatenate((observe(g, prev), TIMES[t % 4096]))


def pad(a):
    return DIR[a[0]] | int(a[1]) * B | int(a[2]) * Y | int(a[3]) * A


def predict(weights, o):
    w, b, u, c, v, d = weights
    return np.tanh(np.tanh(o @ w + b) @ u + c) @ v + d


def pick(z, draw=None):
    if draw is None:
        return (
            int(z[:9].argmax()),
            int(z[10] > z[9]),
            int(z[12] > z[11]),
            int(z[14] > z[13]),
        )
    probs = np.exp(z[:9] - np.max(z[:9])).cumsum()
    u = draw[0] * probs[-1]
    return (
        min(8, int(probs.searchsorted(u))),
        *(
            int(draw[i] < 1 / (1 + math.exp(float(z[j] - z[j + 1]))))
            for i, j in enumerate((9, 11, 13), 1)
        ),
    )


def weights_from(model):
    return [p.detach().cpu().numpy().T.copy() for p in model.parameters()]


def info(r):
    return dict(
        score=score(r),
        x=r[0x20A],
        y=r[0x20E],
        mode=r[0x70],
        lives=r[0x7C],
        meter=r[0xB0],
        speed=r[0xB2],
        missile=r[0xB4],
        hud=hud(r),
        dead=died(r),
        over=game_over(r),
    )
