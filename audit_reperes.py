"""Independent check of the image-based transitions using the original SnesCore.

The live control loop never reads the training journal or any expected timing.
The second calculation uses direct integer arithmetic on the original pixels.
"""

import argparse
import ctypes as c
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from audit_run import View, measure_inputs, probe_inputs
from actor import predict, pick, pad
from game import (
    ROOT,
    HASH,
    CORE,
    ROM,
    START,
    A,
    observe,
    score,
    game_over,
    died,
    progress_mark,
)
from reperes import read_model
from provenance import lines, digest
from verify_result import check_training, require, ORDER


def value(frame, k):
    y, x = divmod(k, 32)
    cells = frame[8 * y : 8 * y + 8, 8 * x : 8 * x + 8].astype(np.int32)
    return int(np.sum((cells >> 11) * 2 + ((cells >> 5) & 63) + (cells & 31) * 2))


def seen(frame, gate):
    k, direction, cut = gate
    brightness = value(frame, k)
    return (2 * brightness > cut) if direction == 1 else (2 * brightness < cut)


def audit(model, limit=55000):
    sys.path.insert(0, str(ROOT / "supplied/gradius-rl"))
    from gradius_harness import SnesCore

    actors = read_model(model)
    require(digest(ROM) == HASH, "Wrong ROM")
    c.CDLL(str(CORE), mode=c.RTLD_GLOBAL)
    core = SnesCore(str(CORE), str(ROM), verbose=False)
    g = View(core)
    r = g.r
    action_hash = hashlib.sha256()
    pixels = hashlib.sha256()
    all_pixels = hashlib.sha256()
    exits = []
    light_samples = []
    closest = None
    movie_frames = 0
    deaths = []
    order = []
    active = 0
    steps = []
    prev = 0
    was = False
    stats = measure_inputs()
    window = {}

    def step(mask):
        core.clear_inputs()
        for b in range(12):
            if mask & (1 << b):
                core.set_joypad(0, b, True)
        core.step()

    def framebuffer():
        nonlocal movie_frames
        require(
            core.frame_w == 256 and core.frame_h >= 224 and core.pixel_format == 2,
            "Frame format",
        )
        frame = np.ascontiguousarray(
            np.ndarray(
                (224, 256),
                dtype="<u2",
                buffer=core.frame,
                strides=(core.frame_pitch, 2),
            )
        )
        all_pixels.update(frame.data)
        movie_frames += 1
        return frame

    try:
        for f in range(1, 4001):
            step(
                START
                if 3050 <= f < 3060 or 3200 <= f < 3210
                else A
                if 3400 <= f < 3410 or 3600 <= f < 3610
                else 0
            )
            framebuffer()
        wait = 0
        while observe(g)[32] == 0:
            require(wait < 480, "No visible target")
            step(0)
            framebuffer()
            wait += 1
        start = hashlib.sha256(core.get_ram()).hexdigest()
        for t in range(1, limit + 1):
            weights, gate = actors[active]
            observation = np.pad(observe(g, prev), (0, 16))
            action = pick(predict(weights, observation))
            probe_inputs(stats, weights, observation, action)
            prev = pad(action)
            action_hash.update(int(prev).to_bytes(2, "little"))
            for offset in range(4):
                step(prev)
                frame = framebuffer()
                pixels.update(frame.data)
                if movie_frames == 10000:
                    window.update(
                        after_menus=movie_frames - 4000,
                        active_frames=(t - 1) * 4 + offset + 1,
                        score=score(r),
                        spare=int(r[0x7C]),
                    )
                if died(r) and not was:
                    deaths.append(4 * (t - 1) + offset + 1)
                was = died(r)
                if r[0x70] == 6 and (not order or r[0x86] != order[-1]):
                    order.append(r[0x86])
            # Counter values are calculated only from the rendered frame.
            # Neither training lengths nor any stored sequence of commands
            # are read while running the emulator.
            tile, direction, cut = gate
            brightness = value(frame, tile)
            light_samples.append(brightness)
            if 2 * brightness > cut if direction == 1 else 2 * brightness < cut:
                exits.append(
                    dict(
                        index=active,
                        tile=tile,
                        sign=direction,
                        twice_threshold=cut,
                        boundary=brightness,
                        previous_extreme=closest,
                        step=t,
                        score=score(r),
                    )
                )
                active += 1
                steps.append(t)
                closest = None
            elif closest is None or direction * (brightness - closest) > 0:
                closest = brightness
            if active == len(actors) or game_over(r):
                break
        result = dict(
            model_sha256=digest(model),
            exits=exits,
            brightness=light_samples,
            steps=t,
            frames=4 * t,
            cue_wait=wait,
            start_sha256=start,
            gate_steps=steps,
            stages=order,
            transitions=active,
            networks=len(actors),
            finished=active == len(actors),
            score=score(r),
            deaths=len(deaths),
            death_frames=deaths,
            over=game_over(r),
            actions_sha256=action_hash.hexdigest(),
            ram_sha256=hashlib.sha256(core.get_ram()).hexdigest(),
            active_rgb565_sha256=pixels.hexdigest(),
            **progress_mark(r),
            same_state_probes=stats,
        )
        end = 0
        if result["mode"] == 15 and result["loop_byte"] == 1:
            for _ in range(16000):
                step(0)
                if r[0x70] != 15:
                    break
                require(r[0x88] == 1 and not died(r), "Unexpected ending")
                framebuffer()
                end += 1
            # The first couple of frames after mode 15 can be in mode 1.
            # Follow the unrecorded, neutral transition to actual play.
            modes = [int(r[0x70])]
            extra = 1
            while r[0x70] != 6:
                require(
                    extra < 600
                    and r[0x70] in (1, 3, 4, 5)
                    and not died(r)
                    and not game_over(r),
                    f"Unexpected state after credits: {modes}",
                )
                step(0)
                extra += 1
                if r[0x70] != modes[-1]:
                    modes.append(int(r[0x70]))
            require(r[0x86] == 0 and r[0x88] == 1 and not died(r), "Next tour missing")
            result["next_tour"] = dict(
                frames_after_movie=extra, modes=modes, **progress_mark(r)
            )
        result.update(
            menu_frames=4000 + wait,
            extra_passive_frames=end,
            rgb565_frames=movie_frames,
            rgb565_sha256=all_pixels.hexdigest(),
            reference_window=window,
        )
        return result
    finally:
        core.close()


def verify(model, report, reference, proof, journal, partial=False):
    meta = json.loads(proof.read_text())
    steps = check_training(model, meta, lines(journal), visual=True)
    expected = [item["start"] + item["length"] for item in meta["networks"]]
    require(
        steps == report["steps"] and expected == report["gate_steps"],
        "Switching decisions differ from training",
    )
    require(meta["neutral_frames"] == report["cue_wait"], "Wrong initial cue")
    require(len(report["brightness"]) == steps, "Missing brightness samples")
    for key in (
        "model_sha256",
        "steps",
        "frames",
        "cue_wait",
        "start_sha256",
        "gate_steps",
        "transitions",
        "networks",
        "finished",
        "score",
        "deaths",
        "death_frames",
        "over",
        "actions_sha256",
        "ram_sha256",
        "stage_index",
        "loop_byte",
        "scene",
        "wave",
        "mode",
        "spare",
    ):
        require(report[key] == reference[key], f"Supplied frontend differs at {key}")
    for key in (
        "active_rgb565_sha256",
        "rgb565_sha256",
        "rgb565_frames",
        "menu_frames",
        "extra_passive_frames",
        "reference_window",
        "next_tour",
    ):
        if key in reference:
            require(report[key] == reference[key], f"Image stream differs at {key}")
    for exit_point, record in zip(report["exits"], meta["networks"], strict=True):
        hi = exit_point["boundary"]
        lo = exit_point["previous_extreme"]
        start = record["start"]
        values = report["brightness"][start : start + record["length"]]
        require(
            [exit_point[k] for k in ("tile", "sign", "twice_threshold")]
            == record["gate"]
            and exit_point["index"] == record["index"]
            and len(values) > 1
            and hi == values[-1]
            and lo
            == (max(values[:-1]) if exit_point["sign"] == 1 else min(values[:-1])),
            "Screen observation did not match the switching rule",
        )
        require(
            lo is not None
            and hi + lo == exit_point["twice_threshold"]
            and exit_point["sign"] * (hi - lo) == record["contrast"],
            f"Observed contrast differs at {record['index']}",
        )
    expected_stages = ORDER[: len(report["stages"])] if partial else ORDER
    require(
        report["stages"] == expected_stages
        and not report["over"]
        and not report["deaths"],
        "Stage or life check failed",
    )
    require(report["finished"], "Not all networks were executed")
    if not partial:
        require(report["mode"] == 15 and report["loop_byte"] == 1, "No ending")
    require(
        report["same_state_probes"]["different_choice"]["no_clock"] == 0,
        "Time code found",
    )
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=55000)
    p.add_argument("--compare", type=Path)
    p.add_argument(
        "--partial",
        action="store_true",
        help="Verify a training prefix without claiming a win",
    )
    p.add_argument(
        "--proof", type=Path, default=Path("output/evidence/provenance-reperes.json")
    )
    p.add_argument(
        "--journal",
        type=Path,
        default=Path("mesures/production/reperes/campagne-journal.jsonl"),
    )
    a = p.parse_args()
    result = audit(a.model, a.limit)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("gate_steps", "exits", "brightness")
            }
        )
    )
    if a.compare:
        verify(
            a.model,
            result,
            json.loads(a.compare.read_text()),
            a.proof,
            a.journal,
            partial=a.partial,
        )
        print("Independent evaluation, gate selection and PPO provenance verified")
