"""Paired longer PPO runs with identical initial neural nets and persistent lanes."""

from workers import context  # Set BLAS variables before importing NumPy.
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SEEDS = (110021, 220033, 330037, 440047, 550051, 660061)
MODEL = Path("output/models/reactif-2937600.pt")
STEPS = 460800
SHARED = Path("mesures/series/departs")
HOSTS = {"mac-m2": "mps", "athena-rtx2060s": "cuda"}


def order(host, seed):
    accel = HOSTS[host]
    return ("cpu", accel) if SEEDS.index(seed) % 2 == 0 else (accel, "cpu")


def prepare(root, model):
    from ppo import torch, PPO
    from perf_env import file_id

    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    source = PPO()
    source.load(model)
    weights = source.weights()
    files = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        agent = PPO(lr=0.00035, weights=weights)
        with torch.no_grad():
            agent.pi[0].weight[:, 112:].zero_()
        dest = root / f"{seed}.pt"
        agent.save(dest, (0, 0, -1))
        files[dest.name] = file_id(dest)
    (root / "origine.json").write_text(
        json.dumps(
            dict(source=str(model), sha256=file_id(model), files=files), indent=2
        )
    )


def run(root, models, host, steps, seeds):
    from perf_env import file_id, utc

    meta = json.loads((models / "origine.json").read_text())
    if steps < 1536 or steps % 1536:
        raise ValueError("Whole batches of 1536 are required")
    if len(set(seeds)) != len(seeds) or any(seed not in SEEDS for seed in seeds):
        raise ValueError("Choose distinct seeds from the predefined series")
    if context.get_start_method() != "spawn":
        raise ValueError("Expected independent spawned workers")
    for seed in seeds:
        model = models / f"{seed}.pt"
        if file_id(model) != meta["files"][model.name]:
            raise ValueError("Initial weights changed")
        for priority, device in enumerate(order(host, seed)):
            if (root / "stop").exists() or (root / host / "stop").exists():
                print("Stopped at a session boundary", flush=True)
                return
            trial = root / host / f"{seed}-{device}"
            if trial.exists():
                data = json.loads((trial / "conditions.json").read_text())
                if (
                    data.get("done")
                    and data["model_sha256"] == file_id(model)
                    and data["decisions"] == steps
                    and data["device"] == device
                    and data["host"] == host
                    and data["priority"] == priority
                    and data["seed"] == seed
                    and all(
                        file_id(trial / "poids" / name) == sha
                        for name, sha in data["checkpoints"].items()
                    )
                ):
                    continue
                raise FileExistsError(f"Inspect unfinished replication in {trial}")
            print(utc(), host, seed, device, "order", priority, flush=True)
            cmd = [
                sys.executable,
                "-u",
                "perf_train.py",
                "--paired-init",
                "--host",
                host,
                "--device",
                device,
                "--out",
                str(trial),
                "--run",
                str(trial / "poids"),
                "--steps",
                str(steps),
                "--seed",
                str(seed),
                "--model",
                str(model),
            ]
            env = os.environ.copy()
            if host == "mac-m2":
                env["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
            start = time.monotonic()
            subprocess.run(cmd, env=env, check=True)
            elapsed = time.monotonic() - start
            path = trial / "conditions.json"
            data = json.loads(path.read_text())
            data.update(priority=priority, seed=seed, wrapper_seconds=round(elapsed, 5))
            path.write_text(json.dumps(data, indent=2))
            print(utc(), "finished", trial, round(elapsed, 2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("prepare", "run"))
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--starts", type=Path, default=SHARED)
    ap.add_argument("--root", type=Path, default=Path("mesures/series/brut"))
    ap.add_argument("--host", choices=list(HOSTS))
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = ap.parse_args()
    if args.action == "prepare":
        prepare(args.starts, args.model)
    elif not args.host:
        ap.error("run requires --host")
    else:
        run(args.root, args.starts, args.host, args.steps, args.seeds)


if __name__ == "__main__":
    main()
