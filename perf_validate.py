"""Rebuild and check the tables without importing PyTorch or running the emulator."""

import argparse
import json
import re
from tempfile import TemporaryDirectory
from pathlib import Path

from perf_check import check, read_rows, save_rows, validate as check_short
from perf_learning_csv import merge
from perf_series import HOSTS, SEEDS, order
from perf_series_csv import validate as check_series


def data(path):
    return json.loads(path.read_text())


def compare(scratch, root):
    files = sorted(p for p in scratch.rglob("*") if p.is_file())
    for p in files:
        rel = p.relative_to(scratch)
        r = root / rel
        check(r.exists(), f"Missing {rel}")
        if p.suffix == ".json":
            agree = data(p) == data(r)
        else:
            agree = p.read_bytes() == r.read_bytes()
        check(agree, f"Different data in {rel}")
    return len(files)


def quality(root, dest):
    # Restate the independent testing plan so changes to perf_quality cannot
    # silently change the number of trials or mix the three test groups.
    schedule = [
        ("reference", 0, None),
        *(("delay", n, None) for n in range(1, 17)),
        *(("phase7", 0, n) for n in range(100, 105)),
        *(("additional", 0, n) for n in range(90_000_001, 90_000_021)),
    ]
    recorded = root / "qualite"
    env = data(recorded / "conditions.json")
    cohort = data(root / "controles.json")
    check(
        env["limit"] == 1500 and env["rom"] == cohort["common"]["rom"],
        "Quality test protocol",
    )
    binary = cohort["binaries"]["mac-m2"]
    check(
        env["core"] == binary["core_sha256"]
        and env["bridge"] == binary["bridge_sha256"],
        "Quality test emulator",
    )
    rows = []
    count = mismatched = 0
    ids = set()
    for host in HOSTS:
        for seed in SEEDS:
            for priority, device in enumerate(order(host, seed)):
                train = root / "brut" / host / f"{seed}-{device}"
                meta = data(train / "conditions.json")
                last = read_rows(train / "progression.jsonl")[-1]["evaluation"]
                record = recorded / "parties" / f"{host}-{seed}-{device}.json"
                ids.add(record)
                x = data(record)
                identity = dict(
                    host=host,
                    device=device,
                    train_seed=seed,
                    order=priority,
                    checkpoint_sha256=meta["checkpoints"]["last.pt"],
                )
                check(
                    all(x[k] == v for k, v in identity.items()),
                    "Wrong policy being evaluated",
                )
                check(x["training_score"] == last["score"], "Wrong prior score")
                trials = x["trials"]
                check(
                    [
                        (r["scenario"], r["neutral_frames"], r["action_seed"])
                        for r in trials
                    ]
                    == schedule,
                    "Wrong quality scenarios or order",
                )
                ref = trials[0]
                matched = all(
                    ref[k] == last[v]
                    for k, v in [
                        ("score", "score"),
                        ("deaths", "lost"),
                        ("first_death", "first"),
                        ("steps", "steps"),
                        ("over", "over"),
                    ]
                )
                mismatched += int(not matched)
                for r in trials:
                    check(
                        0 < r["steps"] <= 1500 and (r["over"] or r["steps"] == 1500),
                        "Short evaluation without game over",
                    )
                    check(
                        0 <= r["score"] <= 999999 and r["deaths"] >= 0,
                        "Invalid score or life count",
                    )
                    check(
                        (not r["deaths"] and r["first_death"] is None)
                        or (r["deaths"] > 0 and 1 <= r["first_death"] <= r["steps"]),
                        "Invalid death timing",
                    )
                    for sha in (
                        r["ram_sha256"],
                        r["actions_sha256"],
                        x["policy_sha256"],
                    ):
                        check(
                            re.fullmatch("[0-9a-f]{64}", sha) is not None,
                            "Invalid SHA-256",
                        )
                    rows.append(
                        dict(
                            **identity,
                            policy_sha256=x["policy_sha256"],
                            training_score=last["score"],
                            reference_matched=matched,
                            **r,
                        )
                    )
                count += 1
    check(
        set((recorded / "parties").glob("*.json")) == ids, "Unexpected evaluation files"
    )
    check(count == 24 and len(rows) == 1008, "Incorrect number of evaluations")
    dest.mkdir(exist_ok=True, parents=True)
    save_rows(dest / "parties.csv", rows)
    summary = dict(
        sessions=count,
        games=len(rows),
        different_references=mismatched,
        games_per_checkpoint=len(schedule),
    )
    (dest / "controles.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path("mesures"))
    parser.add_argument(
        "--initial-only",
        action="store_true",
        help="Check the short suite and one-seed pilot only",
    )
    args = parser.parse_args()
    root = args.root
    with TemporaryDirectory() as d:
        scratch = Path(d)
        check_short(root / "brut", scratch)
        merge(root / "apprentissage", scratch / "apprentissage")
        if not args.initial_only:
            full = root / "series"
            check_series(
                full / "brut",
                full / "departs",
                scratch / "series",
                archive=root / "controles/sources-series.zip",
            )
            plan = full / "perimetre.json"
            if plan.exists() and data(plan)["quality_games"] == 0:
                check(
                    not (full / "qualite/parties.csv").exists(),
                    "Unexpected extra evaluations",
                )
                print("Post-training quality games omitted by scope")
            else:
                print(json.dumps(quality(full, scratch / "series/qualite")))
        count = compare(scratch, root)
        print(f"Verified {count} files against raw logs")


if __name__ == "__main__":
    main()
