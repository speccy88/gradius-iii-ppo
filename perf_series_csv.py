"""Audit every paired session, preserve trial order and export tables for later analysis."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import math
from zipfile import ZipFile

from perf_check import check, read_rows, save_rows
from perf_series import SEEDS, STEPS, HOSTS, order


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(folder, starts, out, seeds=SEEDS, steps=STEPS, archive=None):
    out.mkdir(exist_ok=True, parents=True)
    n = steps // 1536
    plan = folder.parent / "perimetre.json"
    extras = set()
    if plan.exists():
        scope = json.loads(plan.read_text())
        seeds = tuple(scope["paired_seeds"])
        check(
            bool(seeds) and seeds == SEEDS[: len(seeds)],
            "Expected a prefix of paired seeds",
        )
        extras = set(scope["supplementary"])
        possible = {
            f"{host}/{seed}-{device}"
            for host in HOSTS
            for seed in SEEDS
            if seed not in seeds
            for device in order(host, seed)
        }
        check(extras <= possible, "Unexpected supplementary trials")
    expected = {
        folder / host / f"{seed}-{device}"
        for host in HOSTS
        for seed in seeds
        for device in order(host, seed)
    }
    expected.update(folder / cell for cell in extras)
    check(
        {p.parent for p in folder.glob("*/*/conditions.json")} == expected,
        "Missing or unexpected runs",
    )
    source = json.loads((starts / "origine.json").read_text())
    model_hash = {}
    for seed in SEEDS if extras else seeds:
        p = starts / f"{seed}.pt"
        model_hash[seed] = digest(p)
        check(source["files"][p.name] == model_hash[seed], "Modified initial weights")
    timeline, tests, telemetry, summary = [], [], [], []
    by_step = defaultdict(list)
    common = {}
    cores = {}
    for trial in sorted(expected):
        m = json.loads((trial / "conditions.json").read_text())
        host, device, seed = m["host"], m["device"], m["seed"]
        check(trial == folder / host / f"{seed}-{device}", "Mislabeled session")
        check(order(host, seed)[m["priority"]] == device, "Unexpected trial order")
        check(
            m.get("done") and m["updates"] == n and m["decisions"] == steps,
            "Incomplete training",
        )
        check(m["model_sha256"] == model_hash[seed], "Bad starting model")
        check(
            cores.setdefault(host, (m["core_sha256"], m["bridge_sha256"]))
            == (m["core_sha256"], m["bridge_sha256"]),
            "Changed emulator",
        )
        env = m["env"]
        check(
            env["cpu_threads"] == env["interop_threads"] == 1
            and m["worker_start_method"] == "spawn",
            "Process/thread count changed",
        )
        check(
            env["float32_matmul"] == "highest" and env["fallback"] in ("0", "not set"),
            "Unmatched precision or fallback",
        )
        check(
            device == "cpu" or env.get("cuda_available" if device == "cuda" else "mps"),
            "Missing GPU",
        )
        for name, value in {
            **{k: env[k] for k in ("numpy", "python", "psutil")},
            "pytorch": env["pytorch"].split("+")[0],
            "rom": m["rom_sha256"],
            "code": m["code"],
        }.items():
            check(common.setdefault(name, value) == value, f"Unmatched {name}")
        config = read_rows(trial / "poids/sessions.jsonl")
        check(len(config) == 1 and config[0]["from_step"] == 0, "Unexpected resume")
        cfg = config[0]["config"]
        check(
            cfg["seed"] == seed
            and cfg["device"] == device
            and cfg["steps"] == steps
            and cfg["paired_orders"]
            and cfg["clockless"]
            and cfg["survival"]
            and cfg["jitter"] == 16
            and cfg["workers"] == 4
            and cfg["length"] == 384
            and cfg["lr"] == 0.00035
            and cfg["paired_init"].endswith(f"/{seed}.pt"),
            "Unexpected training options",
        )
        names = {"best.pt", "last.pt", "survivor.pt"} | {
            f"checkpoint-{i}.pt" for i in range(100, n + 1, 100)
        }
        check(set(m["checkpoints"]) == names, "Unexpected checkpoints")
        for name, sha in m["checkpoints"].items():
            check(digest(trial / "poids" / name) == sha, "Checkpoint mismatch")
        rows = read_rows(trial / "progression.jsonl")
        train = [r for r in rows if "evaluation" not in r]
        ev = [r for r in rows if "evaluation" in r]
        check(
            [r["update"] for r in train] == list(range(1, n + 1)),
            "Update count mismatch",
        )
        check(
            [r["update"] for r in ev] == sorted({1, n, *range(25, n + 1, 25)}),
            "Evaluation count mismatch",
        )
        check(all(r["step"] == 1536 * r["update"] for r in rows), "Wrong rollout size")
        check(
            all(
                a["elapsed_seconds"] <= b["elapsed_seconds"]
                for a, b in zip(rows, rows[1:])
            )
            and 0
            < rows[0]["elapsed_seconds"]
            <= rows[-1]["elapsed_seconds"]
            <= m["elapsed_seconds"]
            <= m["wrapper_seconds"],
            "Clock mismatch",
        )
        check(
            [
                {k: v for k, v in r.items() if k not in ("elapsed_seconds", "utc")}
                for r in rows
            ]
            == read_rows(trial / "poids/metrics.jsonl"),
            "Timeline differs from training records",
        )
        label = dict(
            host=host,
            device=device,
            seed=seed,
            order=m["priority"],
            paired=seed in seeds,
        )
        totals = {
            k: 0.0 for k in ("collect_ms", "actor_to_host_ms", "update_ms", "check_ms")
        }
        for r in train:
            for key in totals:
                check(math.isfinite(r[key]) and r[key] >= 0, "Negative duration")
                totals[key] += r[key]
            check(
                r["n"] == 1536
                and 0 <= r["gradient_steps"] <= 15
                and len(r["batch_sha256"]) == 64,
                "Incomplete update data",
            )
            if seed in seeds:
                by_step[(seed, r["update"])].append(r["batch_sha256"])
            timeline.append({**label, **r})
        check(
            sum(totals.values()) <= 1000 * m["elapsed_seconds"],
            "Timing intervals overlap",
        )
        for r in ev:
            e = r["evaluation"]
            tests.append(
                dict(
                    **label,
                    update=r["update"],
                    decisions=r["step"],
                    utc=r["utc"],
                    elapsed_s=r["elapsed_seconds"],
                    score=e["score"],
                    steps=e["steps"],
                    deaths=e["lost"],
                    first_death=e["first"],
                    over=e["over"],
                )
            )
        sensors = read_rows(trial / "telemetrie.jsonl")
        check(
            sensors
            and all(
                a["monotonic_ns"] < b["monotonic_ns"]
                for a, b in zip(sensors, sensors[1:])
            ),
            "Missing or reversed sensor records",
        )
        telemetry.extend({**label, **r} for r in sensors)
        best = max(ev, key=lambda r: r["evaluation"]["score"])
        summary.append(
            dict(
                **label,
                start_utc=m["start"],
                end_utc=m["end"],
                wall_s=m["elapsed_seconds"],
                decisions=steps,
                updates=n,
                dps=round(steps / m["elapsed_seconds"], 4),
                gradient_steps=sum(r["gradient_steps"] for r in train),
                **{k: round(v, 4) for k, v in totals.items()},
                last_score=ev[-1]["evaluation"]["score"],
                best_score=best["evaluation"]["score"],
                best_at=best["step"],
                sensor_samples=len(sensors),
                sensor_errors=sum("sensor_error" in r for r in sensors),
            )
        )
    if archive:
        with ZipFile(archive) as z:
            for name, sha in common["code"].items():
                check(
                    hashlib.sha256(z.read(name)).hexdigest() == sha,
                    "Source archive differs from measured code",
                )
    aligned = []
    for (seed, i), ids in sorted(by_step.items()):
        check(
            len(ids) == 4 and (i > 1 or len(set(ids)) == 1), "Unmatched first rollout"
        )
        aligned.append(
            dict(
                seed=seed,
                update=i,
                distinct_batches=len(set(ids)),
                same_input=len(set(ids)) == 1,
            )
        )
    for filename, rows in [
        ("essais", summary),
        ("mises-a-jour", timeline),
        ("evaluations", tests),
        ("telemetrie", telemetry),
        ("appariement", aligned),
    ]:
        save_rows(out / f"{filename}.csv", rows)
    quality = dict(
        trials=len(summary),
        paired_trials=len(summary) - len(extras),
        supplementary_trials=len(extras),
        supplementary=sorted(extras),
        updates=len(timeline),
        decisions=steps * len(summary),
        evaluations=len(tests),
        telemetry=len(telemetry),
        seeds=list(seeds),
        groups=len(aligned),
        identical_groups=sum(r["same_input"] for r in aligned),
        matched_first_batches=True,
        binaries={
            host: dict(core_sha256=v[0], bridge_sha256=v[1])
            for host, v in cores.items()
        },
        common=common,
    )
    (out / "controles.json").write_text(json.dumps(quality, indent=2))
    print(json.dumps({k: v for k, v in quality.items() if k != "common"}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("mesures/series"))
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--archive", type=Path, default=Path("mesures/controles/sources-series.zip")
    )
    a = p.parse_args()
    validate(a.root / "brut", a.root / "departs", a.out or a.root, archive=a.archive)
