"""Second playback route, using the unchanged Python frontend in the supplied zip.

No deserialization, hot start, state branching, access to an input recording,
or video skipping. Reconstructs all button values from the observations.
"""

import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from game import game_over, ROOT, ROM, CORE, HASH, START, A, died, score, progress_mark
from actor import pad, pick, predict, obs
from evaluate import Credits, policy, control


class View:
    def __init__(self, core):
        self.bridge = c.CDLL(str(ROOT / "bridge.so"))
        self.mem = np.ctypeslib.as_array(
            c.cast(core.lib.retro_get_memory_data(2), c.POINTER(c.c_uint8)),
            shape=(131072,),
        )
        self.mem.flags.writeable = False
        self.r = memoryview(self.mem)


def measure_inputs():
    return dict(
        direction_histogram=[0] * 9,
        presses=dict(B=0, Y=0, A=0),
        different_choice=dict(no_objects=0, no_clock=0, clock_only=0),
    )


def probe_inputs(counters, weights, observation, action):
    """Counterfactual decisions on the same state, never sent to the game."""
    counters["direction_histogram"][action[0]] += 1
    for button, pressed in zip(("B", "Y", "A"), action[1:], strict=True):
        counters["presses"][button] += pressed
    for name, slots in (
        ("no_objects", slice(24, 112)),
        ("no_clock", slice(112, None)),
        ("clock_only", slice(0, 112)),
    ):
        masked = observation.copy()
        masked[slots] = 0
        counters["different_choice"][name] += pick(predict(weights, masked)) != action


def audit(model, limit=None, out_dir=None, every=250, effects=False, video=None):
    skills, meta = policy(model, limit)
    sys.path.insert(0, str(ROOT / "supplied/gradius-rl"))
    from gradius_harness import SnesCore

    if hashlib.sha256(ROM.read_bytes()).hexdigest() != HASH:
        raise ValueError("Unexpected ROM")
    c.CDLL(str(CORE), mode=c.RTLD_GLOBAL)
    core = SnesCore(str(CORE), str(ROM), verbose=False)
    g = View(core)
    pixel_hash = hashlib.sha256()
    check_pixels = bool(video and "rgb565_sha256" in video)
    frames = 0

    def capture():
        nonlocal frames
        if core.frame_w != 256 or core.frame_h < 224 or core.pixel_format != 2:
            raise ValueError("Unexpected Snes9x framebuffer")
        data = np.ndarray(
            (224, 256), dtype="<u2", buffer=core.frame, strides=(core.frame_pitch, 2)
        )
        pixel_hash.update(np.ascontiguousarray(data).data)
        frames += 1

    if out_dir:
        out_dir.mkdir(exist_ok=True, parents=True)
    for f in range(1, 4001):
        button = (
            START
            if 3050 <= f < 3060 or 3200 <= f < 3210
            else A
            if 3400 <= f < 3410 or 3600 <= f < 3610
            else 0
        )
        core.clear_inputs()
        if button:
            core.set_joypad(0, button.bit_length() - 1, True)
        core.step()
        if check_pixels and video["menu_frames"]:
            capture()
    r = g.r
    if r[0x20A] != 128 or score(r) != 0 or r[0x70] != 6:
        raise ValueError("Boot mismatch")
    markers = []
    was = False
    prev = 0
    h = hashlib.sha256()
    deaths = []
    scores = []
    stats = measure_inputs()
    passive = used = 0
    for step, (_, w, t, n) in enumerate(control(skills), 1):
        if isinstance(w, Credits):
            w.verify(g, t)
            passive += 1
            prev = 0
        else:
            used += int(t == 0)
            observation = obs(g, prev, t)
            action = pick(predict(w, observation))
            if effects:
                probe_inputs(stats, w, observation, action)
            prev = pad(action)
        core.clear_inputs()
        for b in range(12):
            if prev & (1 << b):
                core.set_joypad(0, b, True)
        h.update(int(prev).to_bytes(2, "little"))
        for j in range(4):
            core.step()
            if check_pixels:
                capture()
            if died(r) and not was:
                deaths.append((step - 1) * 4 + j + 1)
            was = died(r)
        if isinstance(w, Credits) and t + 1 == n:
            w.verify(g, n)
        mark = (r[0x86], r[0x88], r[0x96])
        if not markers or mark != markers[-1]["mark"]:
            markers.append(dict(mark=mark, step=step, score=score(r), spare=r[0x7C]))
        if out_dir and step % every == 0:
            from PIL import Image

            Image.fromarray(core.get_frame_rgb()).save(out_dir / f"{step:06d}.png")
        if step % 1500 == 0:
            scores.append([step, score(r)])
        if step == limit or game_over(r):
            break
    result = dict(
        model=str(model),
        policies_used=used,
        steps=step,
        score=score(r),
        deaths=len(deaths),
        death_frames=deaths,
        milestones=markers,
        score_series=scores,
        over=game_over(r),
        actions_sha256=h.hexdigest(),
        ram_sha256=hashlib.sha256(core.get_ram()).hexdigest(),
        **progress_mark(r),
    )
    if passive:
        result["between_loops_passive_decisions"] = passive
        result["active_decisions"] = step - passive
    if effects:
        result["same_state_probes"] = stats
    if check_pixels:
        # No change to the score, action or RAM checks at the end of policy control.
        core.clear_inputs()
        for i in range(4 * video.get("extra_passive_decisions", 0)):
            core.step()
            capture()
            if died(r) and not was:
                deaths.append(4 * step + i + 1)
            was = died(r)
        result.update(rgb565_frames=frames, rgb565_sha256=pixel_hash.hexdigest())
    core.close()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--snapshots", type=Path)
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument(
        "--effects",
        action="store_true",
        help="Count changed decisions when masking input groups on the same states",
    )
    args = ap.parse_args()
    ref = None
    if args.compare:
        ref = json.loads(args.compare.read_text())
        if "results" in ref:
            ref = ref["results"][0]
    result = audit(
        args.model, args.limit, args.snapshots, args.every, args.effects, ref
    )
    if ref is not None:
        keys = ["score", "steps", "deaths", "actions_sha256", "ram_sha256"]
        if "rgb565_sha256" in ref:
            keys += ["rgb565_frames", "rgb565_sha256", "death_frames"]
        result["comparison"] = {k: ref[k] == result[k] for k in keys}
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("milestones", "score_series")}
        )
    )
    if args.compare and not all(result["comparison"].values()):
        raise SystemExit("Unexpected playback divergence")


if __name__ == "__main__":
    main()
