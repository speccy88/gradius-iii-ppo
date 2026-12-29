"""Export only the neural weights and durations, no states, actions or game assets."""

import argparse
from pathlib import Path
import numpy as np
from evaluate import policy


def export(src, dst, limit=None):
    skills, _ = policy(src, limit)
    if limit and sum(n for w, n in skills) < limit:
        raise ValueError("Insufficient policies for requested duration")
    out = []
    left = limit
    for w, n in skills:
        used = n if left is None else min(n, left)
        out.append((w, used))
        if left is not None:
            left -= used
            if left <= 0:
                break
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = {f"w{i}": np.stack([w[i] for w, n in out]) for i in range(6)}
    np.savez_compressed(dst, lengths=np.array([n for w, n in out], np.int32), **data)
    reloaded, _ = policy(dst)
    assert len(reloaded) == len(out)
    for (a, n), (b, m) in zip(out, reloaded, strict=True):
        assert n == m and all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    print(f"{len(out)} networks, {sum(n for _,n in out)} decisions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    export(args.src, args.dst, args.limit)
