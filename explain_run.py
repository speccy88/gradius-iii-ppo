"""Recompute the controller trace used for the paper and the interactive film.

This tool consumes weights and a ROM. The output is descriptive telemetry.
Neither training nor playback ever reads this file.
"""

from workers import context  # limit BLAS threads before importing NumPy
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json

import numpy as np

from actor import predict, pick, pad
from game import Game, observe, score, ship, hud
from landmarks import first_contact, screen, crossed, LIGHT
from reperes import read_model


# End-of-decision buffers for the illustrated report. All indices are one-based.
PLATES = {
    1, 40, 44, 45, 46, 47, 139, 530, 861, 1170, 1415, 2120, 3000,
    4180, 5320, 7870, 9700, 12000, 13570, 13571, 13572, 14330,
    16840, 17330, 20350, 22050, 23437, 24020, 25350, 26830, 30403,
    33430, 35500, 37200, 37892, 37916,
}


def trace(folder, weights, filename, evidence, shots=None):
    if shots:
        from research.calibration import save
        shots.mkdir(parents=True, exist_ok=True)
    ref = json.loads(evidence.read_text())
    movie = json.loads((evidence.parent / "chapitres-reperes.json").read_text())
    actors = read_model(weights)
    decisions, actions, live, i, prev, details = [], hashlib.sha256(), [], 0, 0, {}
    g = Game()
    try:
        if first_contact(g) != ref["cue_wait"]:
            raise ValueError("Opening differs from audit")
        for step, raw in enumerate(ref["brightness"], 1):
            model, gate = actors[i]
            vector = np.zeros(128, dtype=np.float32)
            vector[:112] = observe(g, prev)
            logits = predict(model, vector)
            choice = pick(logits)
            prev = pad(choice)
            before = ship(g.r)
            actions.update(int(prev).to_bytes(2, "little"))
            g.run(prev, 4, 1)
            if shots and step in PLATES:
                save(shots / f"{step}.png", g.rgb())
            now = screen(g)
            tile, sign, threshold = gate
            y, x = divmod(tile, 32)
            light = int(LIGHT[now[8 * y : 8 * y + 8, 8 * x : 8 * x + 8]].sum())
            if light != raw:
                raise ValueError(f"Brightness mismatch on decision {step}")
            decisions.append([prev, *ship(g.r), score(g.r), light])
            if step in (
                1,
                45,
                1170,
                2120,
                5320,
                9700,
                13570,
                13571,
                13572,
                14330,
                17330,
                22050,
                23437,
                24020,
                25350,
                30403,
                33430,
                37200,
                37892,
            ):
                first = np.tanh(vector @ model[0] + model[1])
                sec = np.tanh(first @ model[2] + model[3])
                details[step] = dict(
                    actor=i + 1,
                    before=before,
                    after=ship(g.r),
                    hud_after=hud(g.r),
                    gate=gate,
                    inputs=vector[:112].tolist(),
                    logits=logits.tolist(),
                    choice=choice,
                    mask=prev,
                    first=first.tolist(),
                    second=sec.tolist(),
                    w0=model[0][:112, 0].tolist(),
                    b0=float(model[1][0]),
                )
            if crossed(now, gate):
                live.append([step, tile, sign, threshold])
                i += 1
        if (
            actions.hexdigest() != ref["actions_sha256"]
            or hashlib.sha256(g.mem).hexdigest() != ref["ram_sha256"]
            or [r[0] for r in live] != ref["gate_steps"]
            or i != len(actors)
            or movie["source_actions"] != actions.hexdigest()
        ):
            raise ValueError("Trace does not match audited run")
        if shots:
            # Passive frames after the final action, including the next loop.
            cursor = 0
            for stop in (640, 1100, 1600, 2600, 4000, 5700, 6300, 6550, 6750, 6908, 7132):
                g.run(0, stop - cursor, 1)
                save(shots / f"after-{stop}.png", g.rgb())
                cursor = stop
            if g.r[0x88] != 1 or g.r[0x70] != 6 or score(g.r) != 391400:
                raise ValueError("First loop did not restart as expected")
        data = dict(
            boot=ref["menu_frames"],
            start=ref["menu_frames"] - ref["cue_wait"],
            frames=ref["rgb565_frames"],
            data=decisions,
            exits=live,
            chapters=[[r["ms"], r.get("step")] for r in movie["entries"]],
        )
        filename.parent.mkdir(parents=True, exist_ok=True)
        filename.write_text(json.dumps(data, separators=(",", ":")) + "\n")
        if folder:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "neural-examples.json").write_text(
                json.dumps(details, indent=1) + "\n"
            )
        print(
            len(decisions),
            "decisions verified,",
            i,
            "visual exits,",
            score(g.r),
            "points",
        )
    finally:
        g.close()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=Path("output/models/reperes.npz"))
    p.add_argument(
        "--evidence", type=Path, default=Path("output/evidence/audit-reperes.json")
    )
    p.add_argument("--out", type=Path, default=Path("docs/media/trace.json"))
    p.add_argument("--details", type=Path)
    p.add_argument("--shots", type=Path, help="Also save lossless example frames")
    a = p.parse_args()
    trace(a.details, a.weights, a.out, a.evidence, a.shots)
