"""Paired Gradius PPO benchmarks. Never modify production checkpoints or game saves."""

from workers import context
import argparse
import os
from pathlib import Path
import json
import time
import math
import numpy as np
from perf_env import Telemetry, file_id, hardware, utc
from perf_fixture import fingerprint, read
import rollout
from campaign import rollout_skill
from game import Game, CORE, HASH, ROOT

# (fixture group, number of episodes, length, minibatch size, epochs)
CASES = {
    "segment": ("segment", 8, 70, 512, 6),
    "general": ("rollout", 6, 384, 512, 5),
    "large512": ("rollout", 16, 512, 512, 5),
    "large8192": ("rollout", 16, 512, 8192, 5),
}


def lane(pipe):
    """One persistent emulator per lane. Resets do not depend on process scheduling."""
    rollout.init_training()
    pipe.send(True)
    try:
        while True:
            msg = pipe.recv()
            if msg is None:
                break
            reset, branch, weights, seed, length = msg
            if reset:
                rollout.reset_training(np.random.default_rng(seed))
            if branch:
                episodes = [
                    rollout_skill(
                        rollout.g,
                        rollout.boot,
                        0,
                        weights,
                        length,
                        seed=seed + j,
                        focus=True,
                    )[0]
                    for j in range(2)
                ]
                result = (episodes, [])
            else:
                episode, scores = rollout.general((weights, seed, length))
                result = ([episode], scores)
            pipe.send(result)
    finally:
        rollout.g.close()
        pipe.close()


class Lanes:
    def __init__(self, count):
        self.n = count
        self.pipes = []
        self.workers = []

    def __enter__(self):
        for _ in range(self.n):
            a, b = context.Pipe()
            child = context.Process(target=lane, args=(b,), daemon=True)
            child.start()
            b.close()
            self.workers.append(child)
            self.pipes.append(a)
        for pipe in self.pipes:
            if not pipe.poll(120) or pipe.recv() is not True:
                raise TimeoutError("Snes9x startup")
        return self

    def collect(self, step, branch, weights, seed, length):
        for i, pipe in enumerate(self.pipes):
            pipe.send((step == 0, branch, weights, seed + 4 * i, length))
        episodes = []
        scores = []
        for pipe in self.pipes:
            if not pipe.poll(120):
                raise TimeoutError("Snes9x collection")
            e, s = pipe.recv()
            episodes.extend(e)
            scores.extend(s)
        return episodes, scores

    def __exit__(self, *exc):
        for pipe in self.pipes:
            try:
                pipe.send(None)
            except (BrokenPipeError, EOFError):
                pass
            pipe.close()
        for child in self.workers:
            child.join(10)
            if child.is_alive():
                child.terminate()
                child.join()


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def memory(device):
    if device == "cuda":
        return dict(
            tensor_bytes=torch.cuda.memory_allocated(),
            reserved_bytes=torch.cuda.memory_reserved(),
            peak_tensor_bytes=torch.cuda.max_memory_allocated(),
        )
    if device == "mps":
        return dict(
            tensor_bytes=torch.mps.current_allocated_memory(),
            driver_bytes=torch.mps.driver_allocated_memory(),
        )
    return {}


def milliseconds(a, b):
    return round((b - a) / 1e6, 5)


def run(args):
    global torch
    from ppo import torch, PPO

    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if args.device == "mps" and (
        not torch.backends.mps.is_available()
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"
    ):
        raise RuntimeError("Requires MPS with unsupported-op fallback off")

    dr = args.out
    dr.mkdir(parents=True, exist_ok=False)
    machine = hardware(torch)
    sources = [
        "perf_env.py",
        "perf_fixture.py",
        "perf_ppo.py",
        "ppo.py",
        "rollout.py",
        "actor.py",
        "game.py",
        "campaign.py",
        "workers.py",
        "bridge.cpp",
    ]
    meta = dict(
        start=utc(),
        env=machine,
        command=vars(args),
        code={s: file_id(ROOT / s) for s in sources},
        model_sha256=file_id(args.model),
        fixture_sha256=file_id(args.fixture),
        snes9x_sha256=file_id(CORE),
        bridge_sha256=file_id(ROOT / "bridge.so"),
        rom_sha256=HASH,
        snes9x_revision="af870e0e46e02c64818d02db221040cc06d4aafc",
        precision="float32",
        clock="perf_counter_ns",
        host=args.host,
    )

    def write_meta():
        (dr / "conditions.json").write_text(json.dumps(meta, indent=2, default=str))

    write_meta()
    before = PPO()
    original = before.load(args.model)
    w0 = before.weights()
    meta["training_checkpoint"] = original
    meta["actor_parameters"] = sum(w.size for w in w0)
    meta["critic_parameters"] = sum(p.numel() for p in before.v.parameters())
    with Telemetry(dr / "telemetrie.jsonl") as telemetry, (
        dr / "iterations.jsonl"
    ).open("w") as log:

        def experiment(case, batch=None, pool=None, parent=None):
            fixed = batch is not None
            branch = case == "segment"
            if fixed:
                _, count, length, bs, epochs = CASES[case]
                group_id = fingerprint(batch)
            else:
                count = pool.n * (2 if branch else 1)
                length = 70 if branch else 384
                bs, epochs = 512, 6 if branch else 5
                group_id = None
            base = dict(
                host=args.host,
                suite=args.suite,
                case=case,
                lanes=count,
                horizon=length,
                emulator_workers=0 if fixed else pool.n,
                minibatch=bs,
                epochs=epochs,
                fixed=fixed,
            )
            for rep in range(-args.warmup, args.repeats):
                order = ["cpu", args.device]
                if rep % 2:
                    order.reverse()
                for pos, device in enumerate(order):
                    telemetry.label = f"{case}-{count}-{rep}-{device}"
                    seed = args.seed + rep * 10000
                    torch.manual_seed(seed)
                    if branch:
                        model = PPO(lr=0.0035, entropy=0.009, device=device, weights=w0)
                    else:
                        model = PPO(device=device)
                        model.load(args.model)
                    sync(device)
                    if device == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    records = []
                    for it in range(1 if fixed else args.iterations):
                        seed_i = seed + it * 128
                        row = base | dict(
                            device=device,
                            rep=rep,
                            warmup=rep < 0,
                            position=pos,
                            iteration=it,
                            seed=seed_i,
                            utc=utc(),
                            monotonic_ns=time.monotonic_ns(),
                        )
                        if fixed:
                            entries = batch
                            t0 = t1 = t2 = time.perf_counter_ns()
                            scores = []
                        else:
                            t0 = time.perf_counter_ns()
                            weights = model.weights()
                            sync(device)
                            t1 = time.perf_counter_ns()
                            entries, scores = pool.collect(
                                it, branch, weights, seed_i, length
                            )
                            t2 = time.perf_counter_ns()
                        stats = model.update(
                            entries,
                            epochs=epochs,
                            bs=bs,
                            gamma=0.997 if branch else 0.994,
                            lam=0.965 if branch else 0.95,
                            kl_limit=float("inf")
                            if fixed
                            else 0.055
                            if branch
                            else 0.035,
                            order_seed=seed_i + 77,
                        )
                        sync(device)
                        t3 = time.perf_counter_ns()
                        t4 = t3
                        if branch and not fixed:
                            learned = model.weights()
                            sync(device)
                            t4 = time.perf_counter_ns()
                            check = rollout_skill(
                                parent[0],
                                parent[1],
                                0,
                                learned,
                                length,
                                cut=40,
                                focus=True,
                            )
                            row["greedy_duration"] = check["length"]
                            row["greedy_death"] = check["dead"]
                        t5 = time.perf_counter_ns() if branch and not fixed else t3
                        if fixed and stats["gradient_steps"] != epochs * math.ceil(
                            count * length / bs
                        ):
                            raise RuntimeError("Fixed-size update was cut short")
                        if not all(math.isfinite(x) for x in stats.values()):
                            raise ValueError("Non-finite PPO metric")
                        # Fingerprinting and logging are deliberately outside all timed sections.
                        row.update(stats)
                        row.update(
                            input_sha256=group_id if fixed else fingerprint(entries),
                            episodes_finished=len(scores),
                            scores=scores,
                            actor_to_host_ms=milliseconds(t0, t1)
                            + milliseconds(t3, t4),
                            collect_ms=milliseconds(t1, t2),
                            update_ms=milliseconds(t2, t3),
                            validate_ms=milliseconds(t4, t5),
                            total_ms=milliseconds(t0, t5),
                            dps=round(stats["n"] * 1e9 / (t5 - t0), 4),
                            update_dps=round(stats["n"] * 1e9 / (t3 - t2), 4),
                            **memory(device),
                        )
                        records.append(row)
                    final = model.weights()
                    delta = math.sqrt(
                        sum(
                            float(np.sum((a - b) ** 2, dtype=np.float64))
                            for a, b in zip(w0, final, strict=True)
                        )
                    )
                    if not math.isfinite(delta) or delta == 0:
                        raise RuntimeError("Actor was not updated")
                    records[-1]["actor_delta_l2"] = delta
                    for row in records:
                        print(json.dumps(row, allow_nan=False), file=log)
                    log.flush()
                    print(
                        case,
                        count,
                        device,
                        rep,
                        round(sum(r["total_ms"] for r in records), 1),
                        sum(r["gradient_steps"] for r in records),
                        flush=True,
                    )
                    del model

        if args.suite == "fixed":
            for name in args.cases:
                group, n, t, *_ = CASES[name]
                experiment(name, batch=read(args.fixture, group, n, t))
        else:
            for workers in args.workers:
                with Lanes(workers) as pool:
                    if "general" in args.cases:
                        experiment("general", pool=pool)
                    if workers == 4 and "segment" in args.cases:
                        g = Game()
                        try:
                            experiment("segment", pool=pool, parent=(g, g.save()))
                        finally:
                            g.close()
    meta["end"] = utc()
    meta["done"] = True
    write_meta()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=("mps", "cuda"), required=True)
    p.add_argument("--host", required=True)
    p.add_argument(
        "--model", type=Path, default=Path("output/models/reactif-2937600.pt")
    )
    p.add_argument("--fixture", type=Path, default=Path("tmp/perf/charge.npz"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--suite", choices=("fixed", "online"), required=True)
    p.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    p.add_argument("--workers", nargs="+", type=int, default=[4, 6])
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--iterations", type=int, default=6)
    p.add_argument("--seed", type=int, default=254011)
    args = p.parse_args()
    if (
        min(args.iterations, args.repeats, *args.workers) < 1
        or args.warmup < 0
        or args.seed < 10000 * args.warmup
    ):
        p.error("Invalid repeat count, process count, or seed")
    run(args)
