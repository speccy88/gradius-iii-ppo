"""Effect of removing signal groups without retraining. Same boot state, draws and policy."""

from workers import context
import argparse
import json
from pathlib import Path
import numpy as np
from actor import pick, pad, obs, predict
from evaluate import policy
from game import game_over, score, died
import rollout
from benchmark import summarize


def run(job):
    name, seed, limit = job
    g = rollout.g
    g.load(rollout.boot)
    draws = np.random.default_rng(seed).random((limit, 4)) if seed is not None else None
    prev = 0
    n = lost = 0
    first = None
    was = False
    for w, duration in weights:
        for t in range(duration):
            o = obs(g, prev, t)
            if name == "no_objects":
                o[24:112] = 0
            if name == "no_clock":
                o[112:] = 0
            if name == "clock_only":
                o[:112] = 0
            p = pick(predict(w, o), None if draws is None else draws[n])
            prev = pad(p)
            g.run(prev, 4, 0)
            n += 1
            if died(g.r) and not was:
                if not first:
                    first = n
                lost += 1
            was = died(g.r)
            if game_over(g.r) or n >= limit:
                return dict(
                    seed=seed,
                    steps=n,
                    score=score(g.r),
                    deaths=lost,
                    first=first,
                    over=game_over(g.r),
                )
    raise ValueError("Model shorter than requested horizon")


def setup(path, limit):
    global weights
    weights, _ = policy(path, limit)
    rollout.init()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--seed", type=int, default=4100)
    ap.add_argument(
        "--conditions",
        nargs="+",
        choices=["intact", "no_objects", "no_clock", "clock_only"],
        default=["intact", "no_objects", "no_clock"],
    )
    args = ap.parse_args()
    res = dict(model=str(args.model), limit=args.limit, groups={})
    with context.Pool(args.workers, setup, (args.model, args.limit)) as pool:
        for name in args.conditions:
            rows = pool.map(
                run,
                [
                    (name, k, args.limit)
                    for k in [None, *range(args.seed, args.seed + args.count)]
                ],
                1,
            )
            summary = summarize(rows[1:]) if args.count else None
            res["groups"][name] = dict(det=rows[0], stochastic=summary, trials=rows[1:])
            print(name, rows[0], None if not summary else summary["mean"], flush=True)
            args.out.parent.mkdir(exist_ok=True, parents=True)
            args.out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
