"""Summarize the verified visual player's gates and local CPU training sessions."""

import argparse
from bisect import bisect_right
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median

from chapters import stage_entries, time_ms
from perf_check import check, save_rows
from verify_result import ORDER


def levels(recording, audit):
    """Intervals are delimited by the observed changes of stage at control boundaries."""
    check(recording["game_cleared"] and not recording["deaths"], "Incomplete game")
    for key in ("model_sha256", "actions_sha256", "steps", "gate_steps", "score"):
        check(recording[key] == audit[key], f"Audit mismatch for {key}")
    starts = stage_entries(recording)
    check([r["stage_index"] for r in starts] == ORDER, "Incomplete stage order")
    ends = starts[1:] + [
        dict(
            step=recording["steps"], score=recording["score"], spare=recording["spare"]
        )
    ]
    gates = audit["gate_steps"]
    rows = []
    for index, (start, end) in enumerate(zip(starts, ends, strict=True), 1):
        a, b = start["step"], end["step"]
        left, right = bisect_right(gates, a), bisect_right(gates, b)
        exits = audit["exits"][left:right]
        gaps = [e["sign"] * (e["boundary"] - e["previous_extreme"]) for e in exits]
        check(gaps and min(gaps) > 0, "No separating contrast")
        rows.append(
            dict(
                level=index,
                stage_index=start["stage_index"],
                movie_start_ms=time_ms(a, recording["menu_frames"]),
                after_step=a,
                through_step=b,
                decisions=b - a,
                score_start=start["score"],
                score_end=end["score"],
                score_gain=end["score"] - start["score"],
                spare_end=end["spare"],
                visual_exits=right - left,
                rising=sum(e["sign"] == 1 for e in exits),
                falling=sum(e["sign"] == -1 for e in exits),
                distinct_tiles=len({e["tile"] for e in exits}),
                min_gap=min(gaps),
                median_gap=median(gaps),
            )
        )
    for column, field in (
        ("decisions", "steps"),
        ("score_gain", "score"),
        ("visual_exits", "networks"),
    ):
        check(
            sum(row[column] for row in rows) == recording[field],
            f"Totals disagree for {field}",
        )
    return rows


def timing(sessions, folder, journal):
    """Estimate active intervals from original training output before any copying.

    The start is Unix time rounded down to seconds. The log's last mtime is
    an approximation of the end, not a high-resolution benchmark. Match every
    logged event against the shareable journal, which omits the pad mask.
    """
    by_start = {}
    for f in folder.glob("reperes*.log"):
        records = [
            json.loads(s)
            for s in f.read_text().splitlines()
            if s.startswith('{"event":')
        ]
        if not records:
            continue
        t = next(r["trial"] for r in records if r["event"] == "update")
        check(t not in by_start, "Duplicate trial sequence")
        by_start[t] = (f, records)
    cursor = 0
    rows = []
    for session in sessions:
        trial = int(session["first_trial"])
        f, records = by_start[trial]
        after = cursor + len(records)
        check(
            [{k: v for k, v in ev.items() if k != "prev"} for ev in records]
            == journal[cursor:after],
            "Logs differ",
        )
        cursor = after
        t0 = datetime.fromisoformat(session["utc"])
        t1 = datetime.fromtimestamp(f.stat().st_mtime, timezone.utc)
        elapsed = (t1 - t0).total_seconds()
        check(0 < elapsed < 86400, "Bad timestamps")
        samples = int(session["ppo_samples"])
        rows.append(
            dict(
                host=session["host"],
                device=session["device"],
                first_trial=trial,
                start_utc=t0.isoformat(),
                log_modified_utc=t1.isoformat(),
                estimated_seconds=round(elapsed, 2),
                ppo_samples=samples,
                estimated_samples_per_s=round(samples / elapsed, 1),
                last_logged_samples_per_s=records[-1]["dps"],
                first_event=cursor - len(records),
                event_count=len(records),
                last_event_type=records[-1]["event"],
            )
        )
    check(cursor == len(journal), "Missing events in the timed logs")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=Path("mesures/production/reperes"))
    parser.add_argument("--evidence", type=Path, default=Path("output/evidence"))
    parser.add_argument(
        "--logs",
        type=Path,
        help="Original, unmodified production logs on the training computer",
    )
    args = parser.parse_args()
    game = json.loads((args.evidence / "reperes.json").read_text())
    audited = json.loads((args.evidence / "audit-reperes.json").read_text())
    summary = levels(game, audited)
    save_rows(args.dir / "niveaux.csv", summary)
    if args.logs:
        with (args.dir / "campagne-sessions.csv").open() as f:
            parts = list(csv.DictReader(f))
        log = [
            json.loads(s)
            for s in (args.dir / "campagne-journal.jsonl").read_text().splitlines()
        ]
        times = timing(parts, args.logs, log)
        save_rows(args.dir / "chronologie.csv", times)
        print(
            len(times),
            "sessions",
            round(sum(t["estimated_seconds"] for t in times)),
            "approximate active seconds",
        )
    print(len(summary), "levels", sum(s["visual_exits"] for s in summary), "gates")
