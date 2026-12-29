"""Generate matched PPO inputs for timing only, from the supplied ROM and our own frozen actor."""

from workers import context  # Set one BLAS thread before loading NumPy.
import argparse
import hashlib
from pathlib import Path
import json
import numpy as np

from campaign import rollout_skill
from evaluate import policy
from game import HASH
import rollout

KEYS = ("obs", "actions", "rewards", "done")


def fingerprint(batch):
    h = hashlib.sha256()
    for episode in batch:
        for a in episode:
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def pack(job):
    path, i = job
    actor = policy(path)[0][0][0]
    rollout.reset_training(np.random.default_rng(i))
    trajectory, _ = rollout.general((actor, 9123 + i, 512))
    segment = None
    if i < 8:
        segment, survived = rollout_skill(
            rollout.g,
            rollout.boot,
            0,
            actor,
            70,
            seed=5625 + i,
            focus=True,
        )
        if not survived:
            raise ValueError("Unexpected short opening segment")
    return trajectory, segment


def make(path, out, workers=2):
    with context.Pool(workers, rollout.init_training) as pool:
        results = pool.map(pack, [(path, i) for i in range(16)], 1)
    arrays = {}
    manifest = dict(
        rom_sha256=HASH,
        model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        sets={},
    )
    for key, episodes in [
        ("rollout", [item[0] for item in results]),
        ("segment", [item[1] for item in results if item[1] is not None]),
    ]:
        for i, label in enumerate(KEYS):
            arrays[f"{key}_{label}"] = np.stack([e[i] for e in episodes])
        manifest["sets"][key] = dict(
            episodes=len(episodes),
            steps=len(episodes[0][1]),
            digest=fingerprint(episodes),
        )
    out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out, **arrays)
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest))


def read(path, key, lanes, length):
    with np.load(path, allow_pickle=False) as z:
        cols = [z[f"{key}_{k}"] for k in KEYS]
    batch = [
        tuple(c[i, : length + int(k == 0)] for k, c in enumerate(cols))
        for i in range(lanes)
    ]
    if any(len(x[1]) != length for x in batch):
        raise ValueError("Unexpected benchmark data shape")
    return batch


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    make(args.model, args.out, args.workers)
