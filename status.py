"""Read-only training summary for this workspace or a copied run directory."""

import argparse
import json
from pathlib import Path


def status(path):
    lines = (path / "metrics.jsonl").read_text().splitlines()
    rows = []
    for row in lines:
        try:
            rows.append(json.loads(row))
        except json.JSONDecodeError:
            pass
    if not rows:
        return
    last = rows[-1]
    if "step" in last:
        tests = [r for r in rows if "evaluation" in r]
        print(f"{path.name} · {last['step']:,} décisions PPO · {last['dps']:.0f}/s")
        if tests:
            best = max(tests, key=lambda r: r["evaluation"]["score"])
            print(
                f"  Meilleur score déterministe {best['evaluation']['score']:,} après {best['step']:,} décisions"
            )
        return
    if not (path / "progress.json").is_file():
        return
    d = json.loads((path / "progress.json").read_text())
    print(
        f"{path.name} · {last['samples']:,} décisions PPO · {last['dps']:.0f}/s · {last['event']} · essai {last.get('trial',d['attempt'])}"
    )
    if not d["skills"]:
        return
    k = d["skills"][-1]
    e = k["end"]
    mark = k.get("mark", {})
    print(
        f"  {d['reached']:,} décisions de jeu · {e['score']:,} pts · {len(d['skills'])} réseaux · indices {mark.get('stage_index','?')}/{mark.get('scene','?')} · vitesse {e['speed']} · réserve {e['lives']}"
    )
    if last["event"] == "update":
        print(
            f"  Itération {last['j']} · parcours déterministe {last['greedy']} décisions · essais survivants {last['survived']}"
        )
    if len(d["skills"]) > 1 and mark:
        cur = 0
        stages = []
        prev = None
        for item in d["skills"]:
            cur += item["length"]
            if "mark" not in item:
                continue
            key = item["mark"]["stage_index"]
            if key != prev:
                stages.append(f"{key}@{cur}")
            prev = key
        print("  Indices aux fins de passage mesurées", " ".join(stages[-12:]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="*")
    a = ap.parse_args()
    for d in a.runs or sorted(Path("runs").iterdir()):
        if (d / "metrics.jsonl").is_file():
            status(d)
