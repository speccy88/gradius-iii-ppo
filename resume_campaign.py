"""Rebuild a training directory from exported weights by playing from power-on.

This is a convenience for resuming a campaign without distributing save states.
The previous results are only used for verification, never as training targets.
"""

from pathlib import Path
import argparse
import hashlib
import json
from actor import info
from game import game_over, Game, died, progress_mark
from campaign import joy, save_skill, skill_path, anchor_path, write_json
from evaluate import policy


def restore(model, dr, evidence=None):
    skills, _ = policy(model)
    dr.mkdir(parents=True, exist_ok=False)
    (dr / "skills").mkdir()
    (dr / "anchors").mkdir()
    g = Game()
    prefix = dict(
        reached=0,
        samples=0,
        attempt=0,
        retries=0,
        skills=[],
        imported_networks=len(skills),
    )
    anchor_path(dr, 0).write_bytes(g.save())
    prev = 0
    actions = hashlib.sha256()
    for index, (w, n) in enumerate(skills):
        for t in range(n):
            prev = joy(g, w, t, prev)
            g.run(prev, 4, 0)
            actions.update(int(prev).to_bytes(2, "little"))
            if died(g.r) or game_over(g.r):
                raise RuntimeError(f"Life lost in segment {index}")
        save_skill(skill_path(dr, index), w, n)
        if index >= len(skills) - 14:
            anchor_path(dr, index + 1).write_bytes(g.save())
        prefix["reached"] += n
        prefix["skills"].append(
            dict(
                index=index,
                length=n,
                prev=prev,
                end=info(g.r),
                mark=progress_mark(g.r),
                attempt=None,
                update=None,
            )
        )
    result = dict(
        steps=prefix["reached"],
        score=info(g.r)["score"],
        actions_sha256=actions.hexdigest(),
        ram_sha256=hashlib.sha256(g.mem).hexdigest(),
    )
    g.close()
    if evidence:
        ref = json.loads(evidence.read_text())
        for k, v in result.items():
            if ref[k] != v:
                raise RuntimeError(f"Playback diverged: {k}")
    write_json(dr / "progress.json", prefix)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("new_directory", type=Path)
    ap.add_argument("--check", type=Path)
    args = ap.parse_args()
    print(json.dumps(restore(args.model, args.new_directory, args.check)))
