"""Time a complete, resumable PPO training session and keep its model checkpoints."""

from workers import context
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from perf_env import Telemetry, utc, file_id, hardware
from game import HASH, ROOT, CORE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("mps", "cuda", "cpu"), required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument(
        "--model", type=Path, default=Path("output/models/reactif-2937600.pt")
    )
    p.add_argument("--steps", type=int, default=460800)
    p.add_argument("--seed", type=int, default=529)
    p.add_argument(
        "--paired-init",
        action="store_true",
        help="Use shared initial critic and dedicated workers",
    )
    args = p.parse_args()
    from ppo import torch

    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if args.device == "mps" and (
        not torch.backends.mps.is_available()
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"
    ):
        raise RuntimeError("Requires MPS without fallback")
    if args.run.exists() or args.out.exists():
        raise FileExistsError(
            "Each measured training session needs fresh output directories"
        )
    args.out.mkdir(exist_ok=False, parents=True)
    cmd = [
        "-u",
        "train.py",
        "--device",
        args.device,
        "--paired-init" if args.paired_init else "--warm",
        str(args.model),
        "--run",
        str(args.run),
        "--workers",
        "4",
        "--length",
        "384",
        "--seed",
        str(args.seed),
        "--steps",
        str(args.steps),
        "--lr",
        "0.00035",
        "--survival",
        "--clockless",
        "--jitter",
        "16",
        "--paired-orders",
    ]
    monitored = [
        "perf_env.py",
        "perf_train.py",
        "train.py",
        "rollout.py",
        "game.py",
        "ppo.py",
        "actor.py",
        "bridge.cpp",
        "workers.py",
    ]
    meta = dict(
        start=utc(),
        host=args.host,
        device=args.device,
        env=hardware(torch),
        command=cmd,
        model_sha256=file_id(args.model),
        rom_sha256=HASH,
        core_sha256=file_id(CORE),
        bridge_sha256=file_id(ROOT / "bridge.so"),
        code={k: file_id(ROOT / k) for k in monitored},
        worker_start_method=context.get_start_method(),
    )
    out = args.out / "conditions.json"
    out.write_text(json.dumps(meta, indent=2))
    with Telemetry(args.out / "telemetrie.jsonl") as mon, (
        args.out / "progression.jsonl"
    ).open("w") as log:
        mon.label = f"training-{args.device}"
        start = time.perf_counter_ns()
        with subprocess.Popen(
            [sys.executable, *cmd], text=True, stdout=subprocess.PIPE
        ) as job:
            for line in job.stdout:
                if not line.startswith("{"):
                    continue
                row = json.loads(line)
                row.update(
                    elapsed_seconds=round((time.perf_counter_ns() - start) / 1e9, 5),
                    utc=utc(),
                )
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                if "evaluation" in row:
                    print(
                        row["step"],
                        row["evaluation"]["score"],
                        row["elapsed_seconds"],
                        flush=True,
                    )
            if job.wait():
                raise subprocess.CalledProcessError(job.returncode, cmd)
        meta["elapsed_seconds"] = round((time.perf_counter_ns() - start) / 1e9, 5)
    if row["step"] < args.steps or "evaluation" not in row:
        raise RuntimeError("Training interrupted")
    meta.update(
        end=utc(),
        done=True,
        decisions=row["step"],
        updates=row["update"],
        checkpoints={p.name: file_id(p) for p in sorted(args.run.glob("*.pt"))},
    )
    out.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
