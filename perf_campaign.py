"""Preserve historical CPU training counts, independently of paired measurements."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
from perf_check import read_rows, save_rows, check


def summarize(run, target, switches, provenance):
    events = read_rows(run / "metrics.jsonl")
    sessions = read_rows(run / "sessions.jsonl")
    evidence = json.loads(provenance.read_text())
    records = evidence["networks"]
    check(
        sum(w["length"] for w in records) == evidence["decisions"],
        "Broken policy chronology",
    )
    # Only the first update and every fifth were written to these historical logs.
    beginnings = {
        r["trial"]: r for r in events if r["event"] == "update" and r["j"] == 1
    }
    boundary = sorted(
        set([0, *[x["from_attempt"] for x in sessions], *switches.keys()])
    )
    last = events[-1]["samples"]
    check(
        all(r["samples"] <= s["samples"] for r, s in zip(events, events[1:])),
        "Sample counter went backwards",
    )
    check(
        all(i in beginnings for i in range(max(beginnings) + 1)),
        "Missing training attempts",
    )
    check(
        evidence["networks"][-1]["trial"] <= max(beginnings), "Missing final PPO update"
    )
    rows = []
    for i, first in enumerate(boundary):
        if first not in beginnings:
            continue
        start = beginnings[first]
        stop = boundary[i + 1] if i + 1 < len(boundary) else max(beginnings) + 1
        meta = next((v for v in sessions if v["from_attempt"] == first), {})
        args = meta.get("config", {})
        machine = switches[max(k for k in switches if k <= first)]
        selected = [s for s in records if first <= s["trial"] < stop]
        samples = (
            beginnings[stop]["samples"] - beginnings[stop]["n"]
            if stop in beginnings
            else last
        ) - (start["samples"] - start["n"])
        rows.append(
            dict(
                host=machine,
                device="cpu",
                first_trial=first,
                last_trial=stop - 1,
                utc=datetime.fromtimestamp(meta["started"], timezone.utc).isoformat()
                if meta
                else None,
                start_step=start["steps"],
                ppo_samples=samples,
                retained=len(selected),
                decisions_in_export=sum(r["length"] for r in selected),
                workers=args.get("workers"),
                per_worker=args.get("per_worker"),
                span=args.get("span"),
                guard=args.get("guard"),
                minimum=args.get("minimum"),
                maximum=args.get("maximum"),
                warm=args.get("warm"),
                precision=args.get("precision"),
                terrain=args.get("terrain"),
                main_route=args.get("main_route"),
            )
        )
    check(sum(r["ppo_samples"] for r in rows) == last, "Incomplete accounting")
    check(
        sum(r["decisions_in_export"] for r in rows) == evidence["decisions"],
        "Unknown origin of exported decisions",
    )
    target.mkdir(parents=True, exist_ok=True)
    save_rows(target / "campagne-sessions.csv", rows)
    with (target / "campagne-journal.jsonl").open("w") as f:
        for row in events:
            # Do not distribute the final controller mask or any emulator checkpoint.
            print(
                json.dumps(
                    {k: v for k, v in row.items() if k != "prev"}, separators=(",", ":")
                ),
                file=f,
            )
    print(
        "historical CPU campaign",
        last,
        "sampled decisions,",
        evidence["decisions"],
        "retained decisions",
        sum(r["retained"] for r in rows),
        "networks",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("provenance", type=Path)
    p.add_argument("--out", type=Path, default=Path("mesures/production"))
    p.add_argument(
        "--switch",
        action="append",
        help="First attempt and host for each change, e.g. 0=mac",
        required=True,
    )
    args = p.parse_args()
    switches = {int(k): v for k, v in (s.split("=", 1) for s in args.switch)}
    if 0 not in switches:
        p.error("Identify the first machine with --switch 0=host")
    summarize(args.run, args.out, switches, args.provenance)
