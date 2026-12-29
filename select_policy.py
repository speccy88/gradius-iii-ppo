"""Development set for rank ordering general PPO checkpoints outside the paper seeds."""

from workers import context
from pathlib import Path
import argparse
import json
import statistics
import rollout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=700)
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from ppo import PPO

    model = PPO()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with context.Pool(args.workers, rollout.init) as pool:
        for path in args.paths:
            steps, updates, _ = model.load(path)
            w = model.weights()
            results = pool.map(
                rollout.evaluate,
                [
                    (w, seed, args.limit)
                    for seed in [None, *range(args.seed, args.seed + args.n)]
                ],
                1,
            )
            values = [i["score"] for i in results]
            report = dict(
                model=str(path),
                step=steps,
                update=updates,
                det=values[0],
                sto=round(statistics.mean(values[1:])),
                values=values[1:],
            )
            print(json.dumps(report), flush=True)
            with open(args.out, "a") as f:
                print(json.dumps(report | dict(results=results)), file=f)


if __name__ == "__main__":
    main()
