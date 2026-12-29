"""Validate the paired perturbation study and the actual meaning of its successes."""

from pathlib import Path
from collections import Counter
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
READ = ROOT / "mesures/robustness"
TRACE = ROOT / "docs/media/trace.json"


def digest(commands):
    return hashlib.sha256(
        b"".join(int(value).to_bytes(2, "little") for value in commands)
    ).hexdigest()


def inspect():
    rows = []
    scenarios = None
    decisions = [r[0] for r in json.loads(TRACE.read_text())["data"]]
    for stem in ["campagne", "reperes"]:
        report = json.loads((READ / f"stress-{stem}.json").read_text())
        trials = report["trials"]
        baseline = trials[0]
        assert (
            baseline["scenario"] == "standard"
            and baseline["cleared"]
            and baseline["deaths"] == 0
        )
        assert len(trials) == 23
        conditions = [
            tuple(
                i[k]
                for k in ["scenario", "menu_delay", "pause", "hold_at", "hold", "seed"]
            )
            for i in trials
        ]
        if scenarios is not None:
            assert conditions == scenarios
        scenarios = conditions
        assert len(set(conditions)) == 23
        if stem == "reperes":
            assert digest(decisions) == baseline["actions_sha256"]
        wins = Counter(i["scenario"] for i in trials if i["cleared"])
        for label, num in Counter(i["scenario"] for i in trials).items():
            rows.append((stem, label, wins[label], num))
        for t in trials[1:]:
            if not t["cleared"]:
                continue
            assert (
                stem == "reperes" and t["same_ram"] and t["score"] == baseline["score"]
            )
            if t["scenario"] == "opening":
                assert (
                    t["same_actions"] and t["start_sha256"] == baseline["start_sha256"]
                )
                assert t["pause"] + t["cue_wait"] == baseline["cue_wait"]
            elif t["scenario"] == "hold":
                assert (
                    t["hold_applied"]
                    and t["hold"] == 4
                    and t["steps"] == len(decisions) - 1
                )
                offset = t["hold_at"] - 1
                assert decisions[offset - 1] == decisions[offset]
                # The external hold replaces one forward pass with the identical action.
                shortened = decisions[:offset] + decisions[offset + 1 :]
                assert digest(shortened) == t["actions_sha256"]
                print("Matching replacement at decision", t["hold_at"])
            else:
                raise AssertionError("New success needs inspection")
    return rows


if __name__ == "__main__":
    for result in inspect():
        print(*result)
