"""Stress the exported policy with a start delay, held inputs, or sampling.
No resets within an episode. No training. Uses a fresh core in each worker.
"""

from workers import context
import argparse
import json
from pathlib import Path
from evaluate import policy, play, compact


def single(args):
    path, delay, offset, seed, limit = args
    result = play(
        *policy(path, limit), delay=delay, pause=offset, seed=seed, limit=limit
    )
    return compact(result)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--delays", type=int, nargs="*", default=[1, 16, 60])
    ap.add_argument("--offsets", type=int, nargs="*", default=[1, 4, 8, 16])
    ap.add_argument("--seeds", type=int, nargs="*", default=[100, 101, 102, 103, 104])
    args = ap.parse_args()
    trials = [(args.model, 0, 0, None, args.limit)]
    trials.extend((args.model, t, 0, None, args.limit) for t in args.delays)
    trials.extend((args.model, 0, t, None, args.limit) for t in args.offsets)
    trials.extend((args.model, 0, 0, t, args.limit) for t in args.seeds)
    results = []
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with context.Pool(args.workers, maxtasksperchild=1) as pool:
        for res in pool.imap(single, trials, 1):
            results.append(res)
            res["same_actions"] = res["actions_sha256"] == results[0]["actions_sha256"]
            data = {"model": str(args.model), "limit": args.limit, "trials": results}
            args.out.write_text(json.dumps(data, indent=2))
            print(
                *(
                    res[key]
                    for key in (
                        "delay",
                        "pause",
                        "seed",
                        "steps",
                        "deaths",
                        "score",
                        "stage_index",
                        "same_actions",
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
