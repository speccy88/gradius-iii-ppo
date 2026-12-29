"""Sanity-check the sustained runs and keep comparable, time-stamped evaluation curves."""

import argparse
import json
from pathlib import Path

from perf_check import check, read_rows, save_rows


def merge(root, destination=None):
    out = destination or root
    out.mkdir(parents=True, exist_ok=True)
    runs = {}
    timeline = []
    temperatures = []
    conditions = []
    for machine, expected_device in (("mac", "mps"), ("athena", "cuda")):
        folder = root / machine
        m = json.loads((folder / "conditions.json").read_text())
        check(
            m.get("done") and m["device"] == expected_device,
            "Incomplete or mislabeled training run",
        )
        rows = read_rows(folder / "progression.jsonl")
        check(rows[-1]["step"] == m["decisions"], "Unexpected decision count")
        check(rows[-1]["update"] == m["updates"], "Unexpected batch count")
        check(
            m["env"]["float32_matmul"] == "highest" and m["env"]["cpu_threads"] == 1,
            "Unmatched precision or threads",
        )
        check(m["env"].get("fallback") in ("0", "not set"), "Fallback requested")
        check(
            all(row["step"] == row["update"] * 1536 for row in rows),
            "Invalid rollout size",
        )
        check(
            all(
                a["elapsed_seconds"] <= b["elapsed_seconds"]
                for a, b in zip(rows, rows[1:])
            ),
            "Nonmonotone wall clock",
        )
        check(
            [r["update"] for r in rows if "evaluation" in r]
            == [1, *range(25, m["updates"] + 1, 25)],
            "Missing evaluations",
        )
        runs[machine] = m
        temperatures.extend(
            dict(host=m["host"], device=m["device"], **r)
            for r in read_rows(folder / "telemetrie.jsonl")
        )
        for row in rows:
            ev = row.get("evaluation")
            output = dict(
                host=m["host"],
                device=m["device"],
                series="evaluation" if ev else "training",
                utc=row["utc"],
                decisions=row["step"],
                update=row["update"],
                elapsed_s=row["elapsed_seconds"],
                dps_trainer=row["dps"],
            )
            if ev:
                output.update(
                    eval_steps=ev["steps"],
                    score=ev["score"],
                    deaths=ev["lost"],
                    first_death=ev["first"],
                    over=ev["over"],
                )
            else:
                output.update(
                    train_episodes=row["episodes"],
                    train_mean_steps=(row["means"] or [None])[0],
                    train_mean_score=(row["means"] or [None, None])[1],
                    train_max_score=row["max_score"],
                    batch_kl=row["kl"],
                    batch_entropy=row["ent"],
                    batch_gradient_steps=row["gradient_steps"],
                    batch_value_loss=row["value_loss"],
                    batch_reward=row["reward"],
                )
            timeline.append(output)
        conditions.append(
            dict(
                host=m["host"],
                device=m["device"],
                decisions=m["decisions"],
                updates=m["updates"],
                wall_s=m["elapsed_seconds"],
                wall_dps=round(m["decisions"] / m["elapsed_seconds"], 3),
                dps_trainer=rows[-1]["dps"],
                evaluations=sum("evaluation" in r for r in rows),
            )
        )
    mac, pc = runs.values()
    for k in (
        "model_sha256",
        "rom_sha256",
        "code",
        "decisions",
        "updates",
        "worker_start_method",
    ):
        check(pc[k] == mac[k], f"Unmatched {k}")
    for name in ("numpy", "python", "psutil"):
        check(pc["env"][name] == mac["env"][name], f"Unmatched {name}")
    check(
        pc["env"]["pytorch"].split("+")[0] == mac["env"]["pytorch"].split("+")[0],
        "Unmatched PyTorch",
    )
    check(
        [v for v in pc["command"] if v != "cuda"]
        == [v for v in mac["command"] if v != "mps"],
        "Unmatched training options",
    )
    save_rows(out / "progression.csv", timeline)
    save_rows(
        out / "evaluations.csv", [x for x in timeline if x["series"] == "evaluation"]
    )
    save_rows(out / "telemetrie.csv", temperatures)
    save_rows(out / "durees.csv", conditions)
    print(
        "Verified two training sessions",
        len(timeline),
        "log records",
        len(temperatures),
        "sensor samples",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "folder", type=Path, nargs="?", default=Path("mesures/apprentissage")
    )
    ap.add_argument("--out", type=Path)
    options = ap.parse_args()
    merge(options.folder, options.out)
