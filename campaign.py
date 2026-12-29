"""Sequential curriculum of feedback PPO policies, evaluated in one uninterrupted game.
Each start was reached by the greedy prefix. No action labels or target controls.
"""

from workers import context
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from game import game_over, Game, died, score, progress_mark
from actor import pick, pad, predict, obs, info, TIMES
from terrain import vision_reward
import rollout


def anchor_path(dr, i):
    return dr / "anchors" / f"{i:05d}.state"


def skill_path(dr, i):
    return dr / "skills" / f"{i:05d}.npz"


def save_skill(path, w, length):
    temp = path.with_suffix(".tmp")
    with open(temp, "wb") as f:
        np.savez(f, length=length, **{f"w{i}": a for i, a in enumerate(w)})
    temp.replace(path)


def read_skill(path):
    with np.load(path, allow_pickle=False) as z:
        return [z[f"w{i}"] for i in range(6)], int(z["length"])


def joy(g, w, t, prev, draw=None):
    return pad(pick(predict(w, obs(g, prev, t)), draw))


def carry_forward(weights, offset):
    """Shift the Fourier origin without changing the previous feedback law."""
    w = [a.copy() for a in weights]
    phase = TIMES[offset].reshape(-1, 2)
    sin, cos = phase[:, 0, None], phase[:, 1, None]
    basis = w[0][-16:].reshape(8, 2, -1)
    a, b = basis[:, 0].copy(), basis[:, 1].copy()
    basis[:, 0] = cos * a - sin * b
    basis[:, 1] = sin * a + cos * b
    return w


def assess(r, old, oldscore, death, focus=False):
    if death:
        return -28.0
    k, s, m = old
    meter = r[0xB0]
    gain = (score(r) - oldscore) / 100.0
    value = min(15.0, max(0.0, gain))
    if meter > k or (meter == 1 and k == 7):
        value += 4.0 if focus else 3.0
    if k > 0 and not meter:
        if focus:
            value += (
                0.0,
                6.0 if s == 0 else -2.0 if s == 1 else -20.0,
                6.0 if not m else 0.0,
                -3.0,
                11.0,
                18.0,
                10.0,
                -12.0,
            )[k & 7]
        else:
            value += (
                0.0,
                5.0 if s == 0 else 1.0 if s == 1 else -7.0,
                5.0 if not m else 0.0,
                1.0,
                7.0,
                11.0,
                9.0,
                -5.0,
            )[k & 7]
    if r[0x70] == 6:
        x, y = r[0x20A], r[0x20E]
        value -= 0.015 * max(
            0.0, (30 - x) / 14, (x - 156) / 68, (abs(y - 128) - 68) / 32
        )
        if focus:
            value -= 0.11 * max(
                0.0, (28 - x) / 20, (x - 102) / 90, (abs(y - 128) - 62) / 34
            )
    return value + 0.03


def rollout_skill(
    g,
    state,
    prev,
    w,
    horizon,
    seed=None,
    cut=None,
    render=0,
    focus=False,
    survival=False,
    terrain=False,
    main_route=False,
):
    g.load(state)
    r = g.r
    draws = (
        np.random.default_rng(seed).random((horizon, 4)) if seed is not None else None
    )
    o = obs(g, prev, 0)
    xx = [o]
    aa = []
    rr = []
    dd = []
    cutstate = None
    cutprev = 0
    summary = None
    for t in range(horizon):
        a = pick(predict(w, o), None if draws is None else draws[t])
        k = (r[0xB0], r[0xB2], r[0xB4])
        sc = score(r)
        # Stage-one boss body. The HP counter goes from 16 to zero. This
        # optional signal goes to the learner only, never to the policy.
        hp = r[0x8C6] if focus and r[0x8D0] == 33 and r[0x8C1] & 128 else 0
        prev = pad(a)
        g.run(prev, 4, max(1, render) if terrain else render)
        diverted = main_route and r[0x70] == 16 and r[0x86] == 4
        death = died(r) or game_over(r) or diverted
        new = obs(g, prev, t + 1)
        reward = assess(r, k, sc, death, focus)
        if hp and r[0x8D0] == 33 and 0 < hp - r[0x8C6] <= 4 and not death:
            reward += 3.0 * (hp - r[0x8C6])
        if survival:
            reward = -6.0 if death else 0.35 + 0.20 * reward
        if terrain and not death:
            # Limit the penalty so survival remains valuable even at a wall.
            reward += (0.29 if survival else 0.85) * vision_reward(g)
        # Finite-horizon subproblem with a survival bonus at the boundary.
        if t == horizon - 1 and not death:
            reward += 3.0
        terminal = death or t == horizon - 1
        reward += (
            0.0 if terminal else 2.0 * rollout.potential(new)
        ) - 2.0 * rollout.potential(o)
        xx.append(new)
        aa.append(a)
        rr.append(reward)
        dd.append(terminal)
        if t + 1 == cut:
            cutstate = g.save()
            cutprev = prev
            summary = info(r)
        if death:
            break
        o = new
    if seed is not None:
        return (np.stack(xx), np.array(aa), np.array(rr), np.array(dd)), not death
    return dict(
        prefix=cutstate,
        prev=cutprev,
        summary=summary,
        length=len(rr),
        dead=death,
        rating=sum(rr[:cut]) + 0.5 * sum(rr[cut:]),
        final=info(r),
    )


cache = (None, None)


def sample(job):
    global cache
    statefile, prev, w, horizon, seed, count, focus, survival, terrain, main_route = job
    if cache[0] != statefile:
        cache = (statefile, statefile.read_bytes())
    return [
        rollout_skill(
            rollout.g,
            cache[1],
            prev,
            w,
            horizon,
            seed + j,
            focus=focus,
            survival=survival,
            terrain=terrain,
            main_route=main_route,
        )
        for j in range(count)
    ]


def write_json(p, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(p)


def load_start(dr):
    if (dr / "progress.json").exists():
        return json.loads((dr / "progress.json").read_text())
    return dict(reached=0, skills=[], samples=0, attempt=0, retries=0)


def reconstruct(g, dr, progress, start=0):
    prev = progress["skills"][start - 1]["prev"] if start else 0
    for i in range(start, len(progress["skills"])):
        item = progress["skills"][i]
        w, n = read_skill(skill_path(dr, i))
        for t in range(n):
            prev = joy(g, w, t, prev)
            g.run(prev, 4, 0)
        if info(g.r) != item["end"] or prev != item["prev"]:
            raise RuntimeError(f"replay diverged at {i}")
        if (i + 1) % 40 == 0:
            anchor_path(dr, i + 1).write_bytes(g.save())
    return prev


def retreat(g, dr, progress, distance):
    """Back up by elapsed decisions, including when the last policies were short."""
    past = progress["skills"]
    covered = count = 0
    while past and covered < distance:
        covered += past.pop()["length"]
        count += 1
    if not count:
        raise ValueError("No learned prefix to backtrack")
    progress["reached"] -= covered
    progress["retries"] = 0
    dest = anchor_path(dr, len(past))
    if not dest.exists():
        start = next(
            j for j in range(len(past) - 1, -1, -1) if anchor_path(dr, j).exists()
        )
        g.load(anchor_path(dr, start).read_bytes())
        reconstruct(g, dr, progress, start=start)
        dest.write_bytes(g.save())
    return count, covered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("runs/campaign"))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--per-worker", type=int, default=3)
    ap.add_argument("--span", type=int, default=56)
    ap.add_argument("--guard", type=int, default=42)
    ap.add_argument("--target", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1701)
    ap.add_argument("--minimum", type=int, default=6)
    ap.add_argument("--maximum", type=int, default=24)
    ap.add_argument("--warm", type=Path)
    ap.add_argument(
        "--visual",
        action="store_true",
        help="Learn a screen-based exit for each actor and exclude all clock inputs",
    )
    ap.add_argument(
        "--rewind",
        type=int,
        default=0,
        help="Resume before a dead end, retraining at least this many decisions",
    )
    ap.add_argument(
        "--adaptive",
        action="store_true",
        help="On difficult sections shorten the horizon and transfer the preceding actor",
    )
    ap.add_argument(
        "--focus",
        action="store_true",
        help="Additional equipment and positioning rewards",
    )
    ap.add_argument(
        "--precision",
        action="store_true",
        help="Allow shorter PPO exercises and emphasize survival from the first trial",
    )
    ap.add_argument(
        "--terrain",
        action="store_true",
        help="Include visual clearance in the reward for the fast maze and bonus room",
    )
    ap.add_argument(
        "--main-route",
        action="store_true",
        help="Treat entering the optional maze portal as failure during training only",
    )
    ap.add_argument(
        "--patience",
        type=int,
        default=32,
        help="Stop to inspect if this many trials fail to reach new ground",
    )
    args = ap.parse_args()
    from ppo import PPO, torch

    dr = args.run
    for k in ("anchors", "skills"):
        (dr / k).mkdir(parents=True, exist_ok=True)
    progress = load_start(dr)
    g = Game()
    if args.visual:
        from landmarks import prepare_visual, fit

        prepare_visual(g, dr, anchor_path(dr, 0))
    elif (dr / "parent.json").is_file() and json.loads(
        (dr / "parent.json").read_text()
    ).get("start") == "visible-target":
        raise ValueError("This run requires --visual")
    t0 = time.monotonic()
    origin = progress["samples"]

    def log(**data):
        data.update(
            steps=progress["reached"],
            samples=progress["samples"],
            dps=round((progress["samples"] - origin) / max(0.1, time.monotonic() - t0)),
        )
        with open(dr / "metrics.jsonl", "a") as f:
            print(json.dumps(data, default=lambda a: a.item()), file=f)
        print(json.dumps(data, default=lambda a: a.item()), flush=True)

    start = len(progress["skills"])
    record = progress["reached"]
    last_advance = progress["attempt"]
    with open(dr / "sessions.jsonl", "a") as f:
        print(
            json.dumps(
                dict(
                    config=vars(args),
                    started=int(time.time()),
                    from_attempt=last_advance,
                    from_step=record,
                ),
                default=str,
            ),
            file=f,
        )
    if (dr / "parent.json").is_file():
        expected = json.loads((dr / "parent.json").read_text())["anchor_sha256"]
        initial = anchor_path(dr, 0).read_bytes()
        if hashlib.sha256(initial).hexdigest() != expected:
            raise ValueError("Damaged or missing continuation state")
        g.load(initial)
    if not anchor_path(dr, start).exists():
        if not anchor_path(dr, 0).exists():
            anchor_path(dr, 0).write_bytes(g.save())
        else:
            g.load(anchor_path(dr, 0).read_bytes())
        reconstruct(g, dr, progress)
        anchor_path(dr, start).write_bytes(g.save())
    if args.rewind:
        count, covered = retreat(g, dr, progress, args.rewind)
        log(event="revisit", count=count, covered=covered)
        write_json(dr / "progress.json", progress)
    recent_failures = 0
    previous_obstacle = 0
    warm = None
    if args.warm:
        agent = PPO()
        agent.load(args.warm)
        warm = agent.weights()
    ctx = context
    with ctx.Pool(args.workers, rollout.init) as pool:
        while progress["reached"] < args.target and not (dr / "stop").exists():
            if progress["attempt"] - last_advance >= args.patience:
                log(event="stalled", record=record)
                break
            i = len(progress["skills"])
            retry = progress["retries"]
            cut = args.span if retry == 0 else max(12, args.span // 2)
            guard = args.guard
            transfer = False
            if args.adaptive and retry:
                minimum = 3 if args.precision else 10
                cut = max(minimum, args.span // (2 if retry == 1 else 4))
                guard = max(minimum, args.guard // (2 if retry == 1 else 3))
                transfer = bool(i and retry == 1)
            survival = args.precision or (args.adaptive and retry > 0)
            horizon = cut + guard
            prev = progress["skills"][-1]["prev"] if i else 0
            state = anchor_path(dr, i).read_bytes()
            # Give caches a unique identity even when backing up to a new branch.
            attempt = progress["attempt"]
            statefile = dr / "anchors" / f"trial-{attempt}.state"
            statefile.write_bytes(state)
            seed = args.seed + attempt * 10007
            torch.manual_seed(seed)
            model = PPO(lr=0.0035, entropy=0.009)
            branch = bool(
                args.adaptive and progress["reached"] < record and attempt % 3 == 0
            )
            if warm is not None and retry % 2 == 0 and not branch:
                model = PPO(lr=0.0035, entropy=0.009, weights=warm)
            g.load(state)
            if warm is None or retry % 2 or branch:
                with torch.no_grad():
                    # Explore activations more aggressively when the gauge is nonempty.
                    model.pi[-1].bias[14] = -1.6 if g.r[0xB0] else -3.0
            if args.focus:
                with torch.no_grad():
                    model.pi[-1].bias[[10, 12]] += 2.0
                    model.pi[-1].bias[14] = -3.4
                    if g.r[0xB2] and g.r[0xB0] < 4:
                        model.pi[-1].bias[14] -= 2.7
                    if g.r[0xB0] >= 4:
                        model.pi[-1].bias[14] += 3.3
            if transfer:
                old, offset = read_skill(skill_path(dr, i - 1))
                model = PPO(lr=0.0016, entropy=0.01, weights=carry_forward(old, offset))
            if args.precision and not transfer and attempt % 2 == 1:
                # Vary the prior on neutral movement to explore fine adjustments.
                with torch.no_grad():
                    model.pi[-1].bias[0] += 0.9
            if args.adaptive and not retry and warm is not None:
                for group in model.opt.param_groups:
                    group["lr"] = 0.002
            if args.visual:
                with torch.no_grad():
                    model.pi[0].weight[:, 112:].zero_()
                    model.v[0].weight[:, 112:].zero_()
            winner = None
            best = -1e10
            explored = survivors = 0
            for j in range(1, args.maximum + 1):
                w = model.weights()
                jobs = [
                    (
                        statefile,
                        prev,
                        w,
                        horizon,
                        seed + j * 128 + k * args.per_worker,
                        args.per_worker,
                        args.focus,
                        survival,
                        args.terrain,
                        args.main_route,
                    )
                    for k in range(args.workers)
                ]
                collected = [x for sub in pool.map(sample, jobs, 1) for x in sub]
                batch = [episode for episode, _ in collected]
                if args.visual:
                    for episode in batch:
                        episode[0][:, 112:] = 0
                m = model.update(
                    batch, epochs=6, bs=512, gamma=0.997, lam=0.965, kl_limit=0.055
                )
                progress["samples"] += m["n"]
                survived = sum(alive for _, alive in collected)
                explored += len(batch)
                survivors += survived
                w = model.weights()
                result = rollout_skill(
                    g,
                    state,
                    prev,
                    w,
                    horizon,
                    cut=cut,
                    focus=args.focus,
                    survival=survival,
                    terrain=args.terrain,
                    main_route=args.main_route,
                )
                if not result["dead"] and result["rating"] > best:
                    best = result["rating"]
                    winner = (w, result, j)
                if j % 5 == 0 or j == 1:
                    log(
                        event="update",
                        i=i,
                        trial=attempt,
                        j=j,
                        survived=survived,
                        greedy=result["length"],
                        best=None if winner is None else round(float(best), 2),
                        **m,
                    )
                if winner and j >= args.minimum:
                    break
                if (
                    args.adaptive
                    and not retry
                    and not winner
                    and j >= 10
                    and not survivors
                ):
                    break
                if (dr / "stop").exists():
                    break
            progress["attempt"] += 1
            statefile.unlink()
            if winner:
                w, result, chosen = winner
                if args.visual:
                    original_cut = cut
                    result = fit(g, state, prev, w, cut, horizon, args.main_route)
                    if result is None:
                        log(event="no_visual_exit", trial=attempt, i=i)
                        winner = None
                    else:
                        cut = result["length"]
            if winner:
                g.load(result["prefix"])
                mark = progress_mark(g.r)
                save_skill(skill_path(dr, i), w, cut)
                anchor_path(dr, i + 1).write_bytes(result["prefix"])
                item = dict(
                    index=i,
                    length=cut,
                    prev=result["prev"],
                    end=result["summary"],
                    attempt=attempt,
                    update=chosen,
                    mark=mark,
                    transferred=transfer,
                )
                if args.visual:
                    item.update(
                        gate=result["gate"],
                        contrast=result["gap"],
                        target=original_cut,
                        horizon=horizon,
                    )
                progress["skills"].append(item)
                progress["reached"] += cut
                if progress["reached"] > record:
                    record = progress["reached"]
                    last_advance = progress["attempt"]
                progress["retries"] = 0
                log(event="accepted", survival=round(survivors / explored, 3), **item)
                if i > 32 and (i - 32) % 40:
                    anchor_path(dr, i - 32).unlink(missing_ok=True)
            elif not (dr / "stop").exists():
                progress["retries"] += 1
                log(
                    event="retry",
                    i=i,
                    trial=attempt,
                    survival=round(survivors / explored, 3),
                )
                if progress["retries"] >= (3 if args.adaptive else 2) and i:
                    if args.adaptive:
                        if (
                            abs(previous_obstacle - progress["reached"])
                            <= 2 * args.span
                        ):
                            recent_failures = min(3, recent_failures + 1)
                        else:
                            recent_failures = 0
                        previous_obstacle = progress["reached"]
                        distance = (2 + recent_failures) * args.span
                    else:
                        distance = sum(v["length"] for v in progress["skills"][-2:])
                    count, covered = retreat(g, dr, progress, distance)
                    log(event="backtrack", count=count, covered=covered)
            write_json(dr / "progress.json", progress)
            if winner and i:
                past = progress["skills"][-2].get("mark")
                if past and (
                    (
                        mark["stage_index"] < past["stage_index"]
                        and (past["stage_index"], mark["stage_index"]) != (6, 4)
                    )
                    or mark["loop_byte"] != past["loop_byte"]
                ):
                    log(event="inspect_transition", mark=mark)
                    break
    g.close()


if __name__ == "__main__":
    main()
