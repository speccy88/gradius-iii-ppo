"""Check the supporting comparisons used in the technical appendix, without a ROM."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "output" / "evidence"
MEASURES = ROOT / "mesures"


def read(p):
    return json.loads(p.read_text())


def fixed_inputs():
    fixed = []
    with (MEASURES / "benchmarks" / "short-runs.csv").open() as f:
        rows = list(csv.DictReader(f))
    for host, device in (("mac-m2", "cpu"), ("mac-m2", "mps"),
                         ("athena-rtx2060s", "cpu"), ("athena-rtx2060s", "cuda")):
        row = {"platform": host, "device": device}
        for case, expected in (("large512", 80), ("large8192", 5)):
            subset = [r for r in rows if r["suite"] == "fixed" and r["case"] == case
                      and r["host"] == host and r["device"] == device and r["warmup"] == "False"]
            assert len(subset) == 12 and {int(r["rep"]) for r in subset} == set(range(12))
            assert all(int(r["transitions"]) == 8192 and int(r["gradient_steps"]) == expected
                       and float(r["collect_ms"]) == 0 for r in subset)
            row[case] = round(median(float(r["update_ms"]) for r in subset), 3)
        fixed.append(row)
    return fixed


def compute():
    provenance = read(EVIDENCE / "provenance-reperes.json")
    audit = read(EVIDENCE / "audit-reperes.json")
    nets = provenance["networks"]
    offsets = Counter()
    durations = []
    prev = 0
    for actor, boundary in zip(nets, audit["exits"], strict=True):
        assert actor["start"] == prev
        assert actor["start"] + actor["length"] == boundary["step"]
        assert actor["selected_update"] >= 1 and actor["first_update_gradients"] > 0
        offsets[actor["length"] - actor["target"]] += 1
        durations.append(actor["length"])
        prev = boundary["step"]
    assert prev == audit["steps"] == 37916
    assert offsets == {0: 1033, -1: 10, -2: 5, 1: 2}
    journal = MEASURES / "production" / "reperes" / "campagne-journal.jsonl"
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    starts = {e["attempt"]: e for e in events if e["event"] == "accepted"}
    for actor in nets:
        record = starts[actor["trial"]]
        assert record["update"] == actor["selected_update"]
        assert record["steps"] == actor["start"] + actor["length"]
        assert record["gate"] == actor["gate"]
    with (MEASURES / "series" / "appariement.csv").open() as f:
        grouped = list(csv.DictReader(f))
    counts = Counter(e["event"] for e in events)
    matching = sum(r["same_input"] == "True" for r in grouped)
    assert (len(grouped), matching) == (900, 134)
    result = dict(fixed_ms=fixed_inputs(), same_batch=matching, grouped_updates=len(grouped),
                  exit_offset_histogram=dict(offsets), unique_tiles=len({a["gate"][0] for a in nets}),
                  duration_range=[min(durations), median(durations), max(durations)],
                  first_update={k:events[0][k] for k in ("survived","n","kl","gradient_steps")},
                  first_selection={k:nets[0][k] for k in ("selected_update","cumulative_samples","length","horizon")},
                  journal_counts=counts)
    (ROOT / "research" / "appendix.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Verified all actor origins, exit offsets and fixed-input timing samples.")


if __name__ == "__main__":
    compute()
