"""Shared reactive policy trained on fresh, single-life episodes."""

import os
from workers import context
import argparse
from contextlib import ExitStack
import hashlib
import time
import json
from pathlib import Path
import numpy as np
import rollout


def fingerprint(trajectories):
    """Hash CPU inputs before the update, with no game states or actions saved."""
    digest = hashlib.sha256()
    for trajectory in trajectories:
        for array in trajectory:
            digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def collect(pools, jobs):
    if len(pools) == 1:
        return pools[0].map(rollout.general, jobs, 1)
    # Keep stream i on the same emulator across updates regardless of CPU speed.
    pending = [
        pool.apply_async(rollout.general, (job,))
        for pool, job in zip(pools, jobs, strict=True)
    ]
    return [result.get(timeout=120) for result in pending]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("runs/reactive"))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--length", type=int, default=384)
    ap.add_argument("--steps", type=int, default=5_000_000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--paired-orders",
        action="store_true",
        help="Seed each CPU minibatch permutation for paired hardware trials",
    )
    ap.add_argument("--seed", type=int, default=73)
    ap.add_argument("--lr", type=float, default=0.00085)
    ap.add_argument("--warm", type=Path, help="Actor-only initialization for a new run")
    ap.add_argument(
        "--paired-init",
        type=Path,
        help="Use a common actor and critic, fixed simulator assignment and detailed timing",
    )
    ap.add_argument(
        "--jitter",
        type=int,
        default=0,
        help="Maximum neutral frames at a training reset",
    )
    ap.add_argument(
        "--clockless",
        action="store_true",
        help="Train with all elapsed-time features disabled",
    )
    ap.add_argument(
        "--survival",
        action="store_true",
        help="Increase survival incentives during training",
    )
    args = ap.parse_args()
    if args.paired_init and (args.warm or not args.paired_orders):
        ap.error("--paired-init needs --paired-orders and replaces --warm")
    if not 0 <= args.jitter <= 64:
        ap.error("Choose a start jitter between 0 and 64 frames")
    from ppo import PPO, torch

    if args.paired_orders:
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    dr = args.run
    dr.mkdir(parents=True, exist_ok=True)
    model = PPO(lr=args.lr, device=args.device)
    last = dr / "last.pt"
    if args.paired_init and last.exists():
        ap.error("Each paired replication needs a fresh run directory")
    step = update = 0
    best = -1
    safety = (-1, -1)
    settings = dict(
        jitter=args.jitter, clockless=args.clockless, survival=args.survival
    )
    protocol = dr / "training_options.json"
    if last.exists():
        existing = (
            json.loads(protocol.read_text())
            if protocol.exists()
            else dict(jitter=0, clockless=False, survival=False)
        )
        if existing != settings:
            ap.error(
                "Resume with the previous training options, or initialize another run using --warm"
            )
        step, update, best = model.load(last)
        logs = dr / "metrics.jsonl"
        if logs.is_file():
            for line in logs.read_text().splitlines():
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "evaluation" in entry and entry["step"] <= step:
                    ev = entry["evaluation"]
                    safety = max(safety, (ev["first"] or ev["steps"] + 1, ev["score"]))
    else:
        if args.paired_init:
            counters = model.load(args.paired_init)
            if (
                tuple(counters) != (0, 0, -1)
                or model.opt.state
                or model.vo.state
                or model.opt.param_groups[0]["lr"] != args.lr
            ):
                ap.error("Invalid optimizer state or learning rate for paired trial")
        if args.warm:
            model.load(args.warm)
            torch.manual_seed(args.seed)
            model = PPO(lr=args.lr, device=args.device, weights=model.weights())
        if args.clockless:
            with torch.no_grad():
                model.pi[0].weight[:, 112:].zero_()
    protocol.write_text(json.dumps(settings, indent=2))
    with open(dr / "sessions.jsonl", "a") as f:
        print(
            json.dumps(
                dict(config=vars(args), from_step=step, started=int(time.time())),
                default=str,
            ),
            file=f,
        )
    origin = step
    t0 = time.monotonic()
    episodes = []

    def log(**data):
        data.update(
            update=update,
            step=step,
            dps=round((step - origin) / (time.monotonic() - t0), 1),
        )
        with open(dr / "metrics.jsonl", "a") as f:
            print(json.dumps(data), file=f)
        print(json.dumps(data), flush=True)

    def sync():
        if not args.paired_init:
            return
        if args.device == "mps":
            torch.mps.synchronize()
        elif args.device == "cuda":
            torch.cuda.synchronize()

    with ExitStack() as stack:
        count = args.workers if args.paired_init else 1
        pools = [
            stack.enter_context(
                context.Pool(
                    args.workers // count,
                    rollout.init_training,
                    (args.jitter, args.clockless, args.survival),
                )
            )
            for _ in range(count)
        ]
        test = stack.enter_context(context.Pool(1, rollout.init))
        sync()
        while step < args.steps and not (dr / "stop").exists():
            before = time.perf_counter_ns()
            w = model.weights()
            after_copy = time.perf_counter_ns()
            batch = collect(
                pools,
                [
                    (w, args.seed + update * args.workers + i, args.length)
                    for i in range(args.workers)
                ],
            )
            after_collect = time.perf_counter_ns()
            update += 1
            for _, res in batch:
                episodes.extend(res)
            trajectories = [e for e, _ in batch]
            sample_id = fingerprint(trajectories) if args.paired_init else None
            before_update = time.perf_counter_ns()
            m = model.update(
                trajectories,
                order_seed=args.seed + update * 128 if args.paired_orders else None,
            )
            sync()
            after_update = time.perf_counter_ns()
            if args.paired_init:
                m.update(
                    batch_sha256=sample_id,
                    actor_to_host_ms=(after_copy - before) / 1e6,
                    collect_ms=(after_collect - after_copy) / 1e6,
                    check_ms=(before_update - after_collect) / 1e6,
                    update_ms=(after_update - before_update) / 1e6,
                )
            step += m["n"]
            if args.paired_init or update % 5 == 0 or update == 1:
                log(
                    **m,
                    episodes=len(episodes),
                    means=[round(v, 1) for v in np.mean(episodes, axis=0).tolist()]
                    if episodes
                    else [],
                    max_score=max((e[1] for e in episodes), default=0),
                )
                episodes = []
            if (
                update % 25 == 0
                or update == 1
                or step >= args.steps
                or (dr / "stop").exists()
            ):
                w = model.weights()
                if args.clockless and np.count_nonzero(w[0][112:]):
                    raise ValueError("Time inputs unexpectedly active")
                result = test.apply(rollout.evaluate, ((w, None, 1500),))
                log(evaluation=result)
                if result["score"] > best:
                    best = result["score"]
                    model.save(dr / "best.pt", (step, update, best))
                safe_key = (result["first"] or result["steps"] + 1, result["score"])
                if safe_key > safety:
                    safety = safe_key
                    model.save(dr / "survivor.pt", (step, update, best))
                if update % 100 == 0:
                    model.save(dr / f"checkpoint-{update}.pt", (step, update, best))
                model.save(dr / "next.pt", (step, update, best))
                os.replace(dr / "next.pt", last)


if __name__ == "__main__":
    main()
