"""Frozen model tests. A fresh Snes9x process for each episode."""

from workers import context
from pathlib import Path
import argparse
import json
import statistics
from evaluate import policy, play, compact


def one(job):
    skills, meta, seed, limit, pause, temp, delay = job
    return play(
        skills, meta, seed=seed, limit=limit, pause=pause, temperature=temp, delay=delay
    )


def summarize(rows):
    v = [r["score"] for r in rows]
    return dict(
        scores=v,
        n=len(v),
        mean=statistics.mean(v),
        median=statistics.median(v),
        stdev=round(statistics.stdev(v), 2) if len(v) > 1 else None,
        no_deaths=sum(r["deaths"] == 0 for r in rows),
        game_overs=sum(r["over"] for r in rows),
    )


def bench(model, limit, seedlist, workers, out, temp=1, perturb=False):
    skills, meta = policy(model, limit)
    if sum(n for _, n in skills) < limit:
        raise ValueError("Incomplete prefix")
    # Send only the relevant prefix to the workers.
    n = 0
    for k, (_, length) in enumerate(skills):
        n += length
        if n >= limit:
            break
    skills = skills[: k + 1]
    if meta:
        meta = meta[: k + 1]
    jobs = [(skills, meta, seed, limit, 0, temp, 0) for seed in [None, None, *seedlist]]
    if perturb:
        jobs.extend(
            (skills, meta, None, limit, p, temp, 0) for p in (1, 2, 4, 8, 16, 32, 64)
        )
    ctx = context
    with ctx.Pool(workers, maxtasksperchild=1) as pool:
        trials = list(pool.imap(one, jobs, chunksize=1))
    a, b = trials[0:2]
    deterministic = (
        a["actions_sha256"] == b["actions_sha256"]
        and a["ram_sha256"] == b["ram_sha256"]
    )
    summary = dict(
        model=str(model),
        limit=limit,
        temperature=temp,
        det=a["score"],
        repeat_equal=deterministic,
        sto=summarize(trials[2 : 2 + len(seedlist)]),
        results=[compact(r) for r in trials],
    )
    if perturb:
        summary["perturb"] = summarize(trials[2 + len(seedlist) :])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--count", type=int, default=5)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--perturb", action="store_true")
    args = ap.parse_args()
    bench(
        args.model,
        args.limit,
        list(range(args.seed, args.seed + args.count)),
        args.workers,
        args.out,
        args.temperature,
        args.perturb,
    )


if __name__ == "__main__":
    main()
