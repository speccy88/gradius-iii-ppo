"""Validate exported campaign parameters against the PPO runs, omitting controller inputs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from campaign import load_start, read_skill, skill_path
from evaluate import policy
from game import HASH


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def network_id(weights):
    h = hashlib.sha256()
    for param in weights:
        h.update(np.ascontiguousarray(param, dtype="<f4").tobytes())
    return h.hexdigest()


def lines(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def trace_training(dr, model, *, verified_skills=None):
    if verified_skills is None:
        skills, _ = policy(model)
    else:
        skills = verified_skills
    progress = load_start(dr)
    if len(progress["skills"]) < len(skills):
        raise ValueError("Run has fewer learned segments than export")
    logs = lines(dr / "metrics.jsonl")
    accepted = {
        row["attempt"]: (i, row)
        for i, row in enumerate(logs)
        if row["event"] == "accepted"
    }
    first = {
        row["trial"]: row for row in logs if row["event"] == "update" and row["j"] == 1
    }
    trail = []
    elapsed = 0
    for i, (w, n) in enumerate(skills):
        item = progress["skills"][i]
        trained, length = read_skill(skill_path(dr, i))
        if n > length or n < 1 or (n != length and i + 1 < len(skills)):
            raise ValueError(f"Invalid duration for network {i}")
        if not all(np.array_equal(x, y) for x, y in zip(trained, w, strict=True)):
            raise ValueError(f"Weight mismatch at network {i}")
        attempt = item["attempt"]
        j, entry = accepted[attempt]
        step = first[attempt]
        if not (
            step["i"] == entry["index"] == i
            and step["gradient_steps"] > 0
            and 1 <= entry["update"] == item["update"]
            and entry["steps"] == elapsed + length
        ):
            raise ValueError(
                f"Missing PPO update or invalid training record at network {i}"
            )
        trail.append(
            dict(
                index=i,
                start=elapsed,
                length=n,
                training_duration=length,
                trial=attempt,
                selected_update=item["update"],
                first_update_gradients=step["gradient_steps"],
                cumulative_samples=entry["samples"],
                weights_sha256=network_id(w),
            )
        )
        elapsed += n
    used_logs = logs[: j + 1]
    counts = Counter(r["event"] for r in used_logs)
    return dict(
        schema=1,
        rom_sha256=HASH,
        model_sha256=digest(model),
        run=dr.name,
        decisions=elapsed,
        segments=len(trail),
        ppo_samples=trail[-1]["cumulative_samples"],
        trials=trail[-1]["trial"] + 1,
        retries=counts["retry"],
        backtracks=counts["backtrack"] + counts["revisit"],
        abandoned_segments=counts["accepted"] - len(trail),
        recorded_sessions=[
            s
            for s in lines(dr / "sessions.jsonl")
            if s["from_attempt"] <= trail[-1]["trial"]
        ],
        networks=trail,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("training", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data = trace_training(a.training, a.model)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print(
        json.dumps(
            {
                k: v
                for k, v in data.items()
                if k not in ("networks", "recorded_sessions")
            }
        )
    )
