"""Validate and combine paired PPO timing records without discarding slow trials."""

import argparse
from collections import defaultdict, Counter
import csv
import json
import math
from pathlib import Path
from statistics import median, quantiles


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save_rows(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for raw in rows:
            writer.writerow(
                {
                    k: json.dumps(v, separators=(",", ":"))
                    if isinstance(v, (dict, list))
                    else v
                    for k, v in raw.items()
                }
            )


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate(root, out, pilot=False):
    rows, samples, metadata = [], [], {}
    config = {}
    for path in sorted(root.glob("*/conditions.json")):
        meta = json.loads(path.read_text())
        args = meta["command"]
        suite = args["suite"]
        host = meta["host"]
        env = meta["env"]
        check(meta.get("done"), f"Incomplete run in {path.parent}")
        check((host, suite) not in metadata, "Duplicate hardware/suite")
        metadata[host, suite] = meta
        spec = {
            k: args[k]
            for k in ("cases", "workers", "warmup", "repeats", "seed", "iterations")
        }
        check(config.setdefault(suite, spec) == spec, "Suite options differ")
        check(
            env["cpu_threads"] == env["interop_threads"] == 1,
            "Unexpected torch threads",
        )
        check(env["float32_matmul"] == "highest", "Unexpected precision")
        check(env.get("fallback") in ("not set", "0"), "MPS fallback on")
        if args["device"] == "mps":
            check(env["mps"], "MPS unavailable")
        elif args["device"] == "cuda":
            check(env["cuda_available"], "CUDA unavailable")
        else:
            raise ValueError("Unexpected device")
        telemetry = read_rows(path.parent / "telemetrie.jsonl")
        check(len(telemetry) > 0, "Missing telemetry")
        samples.extend(dict(host=host, suite=suite, **r) for r in telemetry)
        local = read_rows(path.parent / "iterations.jsonl")
        seen = set()
        for x in local:
            check(
                x["host"] == host and x["suite"] == suite, "Iteration in the wrong file"
            )
            check(x["device"] in ("cpu", args["device"]), "Invalid device")
            check(x["warmup"] == (x["rep"] < 0), "Inconsistent warm-up flag")
            check(
                (x["device"] == "cpu") == ((x["rep"] + x["position"]) % 2 == 0),
                "Invalid device order",
            )
            key = (
                x["case"],
                x["emulator_workers"],
                x["rep"],
                x["device"],
                x["iteration"],
            )
            check(key not in seen, "Duplicate iteration")
            seen.add(key)
            n = x["n"]
            check(
                n > 0
                and 0 < x["update_ms"] <= x["total_ms"] + 0.0001
                and math.isfinite(x["value_loss"]),
                "Bad time or update",
            )
            total = sum(
                x[f"{s}_ms"] for s in ("collect", "update", "validate", "actor_to_host")
            )
            check(abs(total - x["total_ms"]) < 0.0001, "Mismatched timer sum")
            if x["fixed"]:
                check(
                    x["gradient_steps"] == math.ceil(n / x["minibatch"]) * x["epochs"],
                    "Different amount of fixed work",
                )
            if x["device"] != "cpu":
                check(x["tensor_bytes"] > 0, "Model not resident on accelerator")
        if suite == "fixed":
            cases = [(c, 0) for c in spec["cases"]]
        else:
            cases = [
                ("general", w) for w in spec["workers"] if "general" in spec["cases"]
            ]
            if 4 in spec["workers"] and "segment" in spec["cases"]:
                cases.append(("segment", 4))
        expected = {
            (case, w, rep, dev, it)
            for case, w in cases
            for rep in range(-spec["warmup"], spec["repeats"])
            for dev in ("cpu", args["device"])
            for it in range(1 if suite == "fixed" else spec["iterations"])
        }
        check(seen == expected, f"Missing or unexpected iterations in {path.parent}")
        rows.extend(local)
    check(
        len(metadata) == 4 and set(config) == {"online", "fixed"},
        "Expected four experiment directories",
    )
    check(
        {h for h, s in metadata if s == "fixed"}
        == {h for h, s in metadata if s == "online"},
        "Different hosts",
    )
    static = (
        "rom_sha256",
        "snes9x_revision",
        "model_sha256",
        "fixture_sha256",
        "precision",
        "actor_parameters",
        "critic_parameters",
        "training_checkpoint",
    )
    main = next(iter(metadata.values()))
    for m in metadata.values():
        for k in static:
            check(m[k] == main[k], f"Unmatched {k}")
        for k in ("numpy", "python", "psutil"):
            check(m["env"][k] == main["env"][k], f"Unmatched {k}")
        check(
            m["env"]["pytorch"].split("+")[0] == main["env"]["pytorch"].split("+")[0],
            "Torch versions",
        )
        for name, value in main["code"].items():
            if pilot and name == "perf_env.py":
                continue
            check(m["code"][name] == value, f"Unmatched code for {name}")
    paired = defaultdict(list)
    groups = defaultdict(list)
    reps = defaultdict(list)
    batch_inputs = Counter()
    for x in rows:
        group = (x["suite"], x["case"], x["emulator_workers"])
        paired[group + (x["rep"], x["iteration"])].append(x)
        reps[group + (x["host"], x["device"], x["rep"])].append(x)
    for key, trial in paired.items():
        check(
            len(trial) == 4 and len({r["seed"] for r in trial}) == 1,
            "Inconsistent pairing",
        )
        same = len({r["input_sha256"] for r in trial}) == 1
        if key[0] == "fixed" or key[-1] == 0:
            check(same, f"Unexpected mismatch in the controlled inputs {key}")
        if key[-2] >= 0:
            batch_inputs[f'{key[0]}_{"identical" if same else "divergent"}'] += 1
    aggregated = []
    for key, items in sorted(reps.items()):
        suite, case, nw, host, device, rep = key
        total = sum(x["total_ms"] for x in items)
        n = sum(x["n"] for x in items)
        settings = dict(
            suite=suite,
            case=case,
            emulator_workers=nw,
            host=host,
            device=device,
            rep=rep,
            warmup=rep < 0,
        )
        rec = dict(
            settings,
            order=items[0]["position"],
            seed=items[0]["seed"],
            iterations=len(items),
            transitions=n,
            gradient_steps=sum(x["gradient_steps"] for x in items),
            transitions_per_second=round(n * 1000 / total, 4),
            actor_delta_l2=items[-1]["actor_delta_l2"],
        )
        for name in (
            "actor_to_host_ms",
            "collect_ms",
            "update_ms",
            "validate_ms",
            "total_ms",
        ):
            rec[name] = round(sum(x[name] for x in items), 5)
        aggregated.append(rec)
        if rep >= 0:
            groups[key[:-1]].append(rec)
    summary = []
    for group, items in sorted(groups.items()):
        row = {
            k: items[0][k]
            for k in ("suite", "case", "emulator_workers", "host", "device")
        }
        values = [x["transitions_per_second"] for x in items]
        q = (
            quantiles(values, n=4, method="inclusive")
            if len(values) > 1
            else values * 3
        )
        row.update(
            repeats=len(items),
            median_dps=round(median(values), 3),
            q1_dps=round(q[0], 3),
            q3_dps=round(q[2], 3),
            median_update_ms_per_batch=round(
                median(x["update_ms"] / x["iterations"] for x in items), 3
            ),
            median_collect_ms_per_batch=round(
                median(x["collect_ms"] / x["iterations"] for x in items), 3
            ),
        )
        summary.append(row)
    out.mkdir(parents=True, exist_ok=True)
    save_rows(out / "iterations.csv", rows)
    save_rows(out / "telemetrie.csv", samples)
    save_rows(out / "repetitions.csv", aggregated)
    save_rows(out / "descriptif.csv", summary)
    result = dict(
        pilot=pilot,
        validated=True,
        suites=config,
        total_rows=len(rows),
        warmup_rows=sum(x["warmup"] for x in rows),
        telemetry_rows=len(samples),
        repetitions_without_warmups=sum(not x["warmup"] for x in aggregated),
        input_groups_without_warmup=batch_inputs,
        **{k: main[k] for k in static},
    )
    (out / "controles.json").write_text(json.dumps(result, indent=2))
    print(
        len(rows), "iterations,", len(samples), "sensor readings,", dict(batch_inputs)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--pilot",
        action="store_true",
        help="Commissioning only, allow a difference in hardware metadata collection",
    )
    args = p.parse_args()
    validate(args.raw, args.out, args.pilot)
