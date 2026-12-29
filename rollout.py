"""Process-local simulator and on-policy trajectories."""

from game import game_over, Game, died, score
from actor import obs, predict, pad, pick, info
import numpy as np


def init():
    global g, boot, prev, tick
    g = Game()
    boot = g.save()
    prev = tick = 0


def init_training(jitter=0, clockless=False, survival=False):
    """Training-only options. The evaluator always starts with the standard boot."""
    global offsets, without_time, favor_survival, initial
    init()
    offsets, without_time, favor_survival = jitter, clockless, survival
    initial = True


def reset_training(rng):
    global tick, prev
    g.load(boot)
    if offsets:
        g.run(0, int(rng.integers(0, offsets + 1)), 0)
    tick = prev = 0


def training_observation():
    o = obs(g, prev, tick)
    if without_time:
        o[112:] = 0
    return o


def potential(o):
    return 1.2 * o[31] + 0.18 * o[32] * (1 - abs(o[36]))


def step_reward(r, before, oldscore, death):
    # Score and bonuses come solely from events produced in the game.
    k = r[0xB0]
    gain = (score(r) - oldscore) / 100
    pickup = k > before or (before == 7 and k == 1)
    use = before and not k and not death
    power = (0, 1.0, 3.0, 1.5, 4.0, 5.0, 4.0, -1.0)[before & 7] if use else 0.0
    return min(5, max(0, gain)) + 0.65 * pickup + power - 9.0 * death + 0.015


def survival_reward(r, before, oldscore, death, o):
    """Reward staying alive and acquiring useful equipment; no action labels."""
    if death:
        return -26.0
    # Cap the value of a kill so it never pays to die for one target.
    base = step_reward(r, before, oldscore, False)
    # Nearby active object and nearby bullet, normalized by 1/(1+d/40).
    danger = max(0.0, o[47] - 0.63, 1.35 * (o[55] - 0.49))
    # Large displacements away from the center line increase terrain exposure.
    edge = max(0.0, abs(o[1]) - 0.51, o[0] - 0.16)
    return 0.55 * base + 0.080 - 0.30 * danger - 0.085 * edge


def general(job):
    global g, prev, tick, initial
    weights, seed, length = job
    rng = np.random.default_rng(seed)
    draws = rng.random((length, 4))
    if initial and offsets:
        reset_training(rng)
    initial = False
    o = training_observation()
    observations = [o]
    actions = []
    rewards = []
    ends = []
    results = []
    r = g.r
    for u in draws:
        a = pick(predict(weights, o), u)
        meter = r[0xB0]
        oldscore = score(r)
        prev = pad(a)
        g.run(prev, 4, 0)
        tick += 1
        death = died(r)
        term = death or tick >= 3000 or game_over(r)
        new = training_observation()
        base = (
            survival_reward(r, meter, oldscore, death, new)
            if favor_survival
            else step_reward(r, meter, oldscore, death)
        )
        reward = base + (0.994 * potential(new) if not term else 0) - potential(o)
        if term:
            results.append((tick, score(r)))
            reset_training(rng)
            new = training_observation()
        observations.append(new)
        actions.append(a)
        rewards.append(reward)
        ends.append(term)
        o = new
    return (
        np.stack(observations),
        np.array(actions),
        np.array(rewards),
        np.array(ends),
    ), results


def evaluate(job):
    weights, seed, limit = job
    # Use a separate worker from collection, allow automatic respawns.
    g.load(boot)
    u = np.random.default_rng(seed).random((limit, 4)) if seed is not None else None
    p = 0
    lost = 0
    was = False
    first = None
    for i in range(limit):
        a = pick(predict(weights, obs(g, p, i)), None if u is None else u[i])
        p = pad(a)
        g.run(p, 4, 0)
        now = died(g.r)
        if now and not was:
            lost += 1
            if first is None:
                first = i + 1
        was = now
        if game_over(g.r):
            break
    return dict(seed=seed, steps=i + 1, lost=lost, first=first, **info(g.r))
