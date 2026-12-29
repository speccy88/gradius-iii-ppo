"""Measure the final checkpoints on a common host, outside all timed training sessions."""

from workers import context
import argparse
from pathlib import Path
import platform
import json
import sys

from evaluate import play
from game import HASH, CORE, ROOT
from perf_check import check, read_rows, save_rows
from perf_series import order, SEEDS, STEPS, HOSTS
from provenance import digest, network_id

LIMIT = 1500


def conditions():
    return [
        ("reference", 0, None),
        *(("delay", frames, None) for frames in range(1, 17)),
        *(("phase7", 0, seed) for seed in range(100, 105)),
        *(("additional", 0, seed) for seed in range(90_000_001, 90_000_021)),
    ]


def one(job):
    weights, scenario, pause, seed = job
    report = play([(weights, LIMIT)], seed=seed, limit=LIMIT, pause=pause)
    return dict(
        scenario=scenario,
        neutral_frames=pause,
        action_seed=seed,
        **{
            key: report[key]
            for key in (
                "score",
                "steps",
                "first_death",
                "deaths",
                "over",
                "stage_index",
                "actions_sha256",
                "ram_sha256",
            )
        },
    )


def frozen(path):
    from ppo import PPO
    import numpy as np

    net = PPO()
    n, updates, _ = net.load(path)
    check(n == STEPS and updates == STEPS // 1536, "Unexpected final checkpoint")
    w = net.weights()
    check(not np.count_nonzero(w[0][112:]), "Unexpected active clock")
    return w


def run(root, out, host, seed, device, pool):
    folder = root / "brut" / host / f"{seed}-{device}"
    meta = json.loads((folder / "conditions.json").read_text())
    check(
        meta["done"]
        and meta["seed"] == seed
        and meta["device"] == device
        and meta["host"] == host
        and meta["decisions"] == STEPS,
        "Bad run metadata",
    )
    model = folder / "poids/last.pt"
    sha = digest(model)
    check(sha == meta["checkpoints"]["last.pt"], "Wrong final policy")
    evaluation = read_rows(folder / "progression.jsonl")[-1]
    check(
        evaluation["step"] == STEPS and "evaluation" in evaluation,
        "Missing training evaluation",
    )
    expected = evaluation["evaluation"]
    identity = dict(
        host=host,
        device=device,
        train_seed=seed,
        order=meta["priority"],
        checkpoint_sha256=sha,
    )
    out.mkdir(exist_ok=True, parents=True)
    f = out / f"{host}-{seed}-{device}.json"
    inputs = conditions()
    if f.exists():
        record = json.loads(f.read_text())
        check(
            all(record[k] == v for k, v in identity.items()),
            "Existing file from a different run",
        )
    else:
        w = frozen(model)
        jobs = [(w, *case) for case in inputs]
        trials = list(pool.imap(one, jobs, 1))
        record = dict(
            **identity,
            policy_sha256=network_id(w),
            training_score=expected["score"],
            trials=trials,
        )
        tmp = f.with_suffix(".part")
        tmp.write_text(json.dumps(record, indent=2))
        tmp.replace(f)
    trials = record["trials"]
    check(
        inputs
        == [(r["scenario"], r["neutral_frames"], r["action_seed"]) for r in trials],
        "Unexpected game schedule",
    )
    for row in trials:
        check(
            0 < row["steps"] <= LIMIT
            and (row["over"] or row["steps"] == LIMIT)
            and row["score"] >= 0
            and (row["deaths"] == 0) == (row["first_death"] is None),
            "Incomplete game",
        )
    matched = all(
        trials[0][k] == expected[ev]
        for k, ev in [
            ("score", "score"),
            ("steps", "steps"),
            ("deaths", "lost"),
            ("first_death", "first"),
            ("over", "over"),
        ]
    )
    print(
        host,
        device,
        seed,
        len(trials),
        "games",
        trials[0]["score"],
        "reference matched",
        matched,
        flush=True,
    )
    return [
        {
            **identity,
            "policy_sha256": record["policy_sha256"],
            "training_score": expected["score"],
            "reference_matched": matched,
            **row,
        }
        for row in trials
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("mesures/series"))
    p.add_argument("--out", type=Path)
    p.add_argument("--host", nargs="+", choices=list(HOSTS), default=list(HOSTS))
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=list(SEEDS), default=list(SEEDS)
    )
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if (
        len(set(a.seeds)) != len(a.seeds)
        or len(set(a.host)) != len(a.host)
        or a.workers < 1
    ):
        p.error("Use distinct seeds and machines, and a positive worker count")
    out = a.out or a.root / "qualite"
    out.mkdir(exist_ok=True, parents=True)
    import numpy as np
    import torch

    env = dict(
        platform=sys.platform,
        arch=platform.machine(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        rom=HASH,
        core=digest(CORE),
        bridge=digest(ROOT / "bridge.so"),
        code={
            p: digest(ROOT / p)
            for p in (
                "perf_quality.py",
                "evaluate.py",
                "actor.py",
                "game.py",
                "ppo.py",
                "bridge.cpp",
                "workers.py",
            )
        },
        limit=LIMIT,
    )
    metadata = out / "conditions.json"
    if metadata.exists():
        check(
            json.loads(metadata.read_text()) == env,
            "Quality evaluation environment changed",
        )
    else:
        metadata.write_text(json.dumps(env, indent=2))
    results = []
    with context.Pool(a.workers, maxtasksperchild=1) as pool:
        for host in a.host:
            for seed in a.seeds:
                for device in order(host, seed):
                    folder = out / "parties"
                    results.extend(run(a.root, folder, host, seed, device, pool))
    count = len(a.host) * len(a.seeds) * 2
    check(len(results) == count * len(conditions()), "Game count mismatch")
    is_complete = count == len(HOSTS) * len(SEEDS) * 2
    misses = sum(
        not r["reference_matched"] and r["scenario"] == "reference" for r in results
    )
    print(len(results), "games,", misses, "reference mismatches")
    if is_complete:
        save_rows(out / "parties.csv", results)
        (out / "controles.json").write_text(
            json.dumps(
                dict(
                    sessions=count,
                    games=len(results),
                    different_references=misses,
                    games_per_checkpoint=len(conditions()),
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
