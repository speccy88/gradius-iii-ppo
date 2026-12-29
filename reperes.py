"""A PPO controller with learned visual transitions, no actor clock or scripted durations."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

from actor import info
from campaign import load_start, skill_path, read_skill, write_json
from game import Game, died, game_over, progress_mark, score
from landmarks import COLS, ROWS, crossed, first_contact, reactive, screen
from provenance import digest, trace_training

SHAPES = [(112, 64), (64,), (64, 64), (64,), (64, 15), (15,)]


def read_model(path):
    with np.load(path, allow_pickle=False) as z:
        if len(z.files) != 7 or set(z.files) != {"gates", *[f"w{j}" for j in range(6)]}:
            raise ValueError("Expected visual classifiers and weights only")
        gates = z["gates"]
        count = len(gates)
        if (
            not count
            or gates.shape != (count, 3)
            or gates.dtype != np.int32
            or np.any(gates[:, 0] < 0)
            or np.any(gates[:, 0] >= ROWS * COLS)
            or not np.isin(gates[:, 1], [-1, 1]).all()
            or np.any(gates[:, 2] <= 0)
            or np.any(gates[:, 2] >= 2 * 187 * 64)
        ):
            raise ValueError("Invalid visual classifier")
        arrays = []
        for j, shape in enumerate(SHAPES):
            value = z[f"w{j}"]
            if (
                value.shape != (count, *shape)
                or value.dtype != np.float32
                or not np.isfinite(value).all()
            ):
                raise ValueError("Invalid reactive policy")
            arrays.append(value)
    # Restore 16 zero rows only for exact numerical compatibility with the
    # original matrix layout. No periodic inputs or elapsed time are provided.
    arrays[0] = np.pad(arrays[0], ((0, 0), (0, 16), (0, 0)))
    return [
        ([array[i] for array in arrays], tuple(int(k) for k in test))
        for i, test in enumerate(gates)
    ]


def export(run, dest, proof):
    progress = load_start(run)
    meta = json.loads((run / "parent.json").read_text())
    if meta.get("start") != "visible-target":
        raise ValueError("Expected visual training")
    actors = []
    tests = []
    for i, item in enumerate(progress["skills"]):
        weights, n = read_skill(skill_path(run, i))
        if n != item["length"] or np.count_nonzero(weights[0][112:]):
            raise ValueError(f"Non-reactive network at {i}")
        weights[0] = weights[0][:112]
        actors.append(weights)
        tests.append(item["gate"])
    if not actors:
        raise ValueError("No trained policies")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".partial.npz")
    np.savez_compressed(
        tmp,
        gates=np.asarray(tests, np.int32),
        **{f"w{j}": np.stack([w[j] for w in actors]) for j in range(6)},
    )
    active = read_model(tmp)
    verified = []
    for (w, gate), record in zip(active, progress["skills"], strict=True):
        if list(gate) != record["gate"]:
            raise ValueError("Gate serialization mismatch")
        verified.append((w, record["length"]))
    evidence = trace_training(run, tmp, verified_skills=verified)
    evidence.update(
        start=meta["start"],
        neutral_frames=meta["neutral_frames"],
        policy_features=112,
        classifier="8x8-brightness",
    )
    for row, record in zip(evidence["networks"], progress["skills"], strict=True):
        row.update({k: record[k] for k in ("gate", "contrast", "horizon", "target")})
    tmp.replace(dest)
    proof.parent.mkdir(parents=True, exist_ok=True)
    write_json(proof, evidence)
    return {
        k: v for k, v in evidence.items() if k not in ("networks", "recorded_sessions")
    }


def play(
    actors,
    *,
    limit=55000,
    delay=0,
    pause=0,
    hold_at=0,
    hold=0,
    seed=None,
    show=None,
    extra=0,
    render=False,
    full=False,
    show_after=0,
):
    """The global limit is an evaluation cutoff and can never advance an actor."""
    if (
        limit < 1
        or min(delay, pause, hold, hold_at, extra) < 0
        or bool(hold_at) != bool(hold)
    ):
        raise ValueError("Bad evaluation range")
    if full and (extra or delay or pause or hold):
        raise ValueError("Use the standard start and natural ending for --full")
    if show_after < 0 or (show_after and (not show or full)):
        raise ValueError("Fast-forwarding is for live playback only")
    g = Game(delay=delay, boot=not full)
    try:
        movie_hash = hashlib.sha256()
        active_hash = hashlib.sha256()
        menu = passive = 0
        window = {}

        def present(active=False):
            image = screen(g)
            if full:
                movie_hash.update(image.data)
            if active:
                active_hash.update(image.data)
                # The report counts 6,000 frames from the end of the menus.
                # Include the wait for the first target, even when it ends
                # in the middle of a four-frame action. Never feed this back.
                if full and menu + frames == 10000:
                    window.update(
                        after_menus=6000,
                        active_frames=frames,
                        score=score(g.r),
                        spare=int(g.r[0x7C]),
                    )
            if show:
                show(image)

        if full:
            g.boot(capture=lambda *args: present())
            menu = 4000
        if pause:
            g.run(0, pause, 1)
        waited = first_contact(g, callback=(lambda *args: present()) if full else None)
        if full:
            menu += waited
        state = hashlib.sha256(g.mem).hexdigest()
        rng = np.random.default_rng(seed) if seed is not None else None
        action_hash = hashlib.sha256()
        death_frames = []
        events = []
        gate_steps = []
        mark = None
        prev = index = frames = 0
        previous_death = False
        applied = False

        def advance(mask, n):
            nonlocal frames, previous_death
            if full or render or (show and frames >= 4 * show_after):
                for _ in range(n):
                    g.run(mask, 1, 2)
                    frames += 1
                    present(True)
                    if died(g.r) and not previous_death:
                        death_frames.append(frames)
                    previous_death = died(g.r)
            else:
                g.run(mask, n, 1)
                frames += n
                if died(g.r) and not previous_death:
                    death_frames.append(frames)
                previous_death = died(g.r)

        for step in range(1, limit + 1):
            if step == hold_at:
                advance(prev, hold)
                applied = True
            weights, gate = actors[index]
            prev = reactive(
                weights, g, prev, rng.random(4) if rng is not None else None
            )
            action_hash.update(int(prev).to_bytes(2, "little"))
            advance(prev, 4)
            key = (g.r[0x86], g.r[0x88], g.r[0x70], g.r[0x96])
            if key != mark:
                mark = key
                events.append(dict(step=step, **(info(g.r) | progress_mark(g.r))))
            # This is the sole network-switch condition. No duration lookup.
            if crossed(screen(g), gate):
                index += 1
                gate_steps.append(step)
            if index == len(actors) or game_over(g.r):
                break
        result = dict(
            delay=delay,
            pause=pause,
            seed=seed,
            hold_at=hold_at,
            hold=hold,
            hold_applied=applied,
            cue_wait=waited,
            start_sha256=state,
            steps=step,
            frames=frames,
            finished=index == len(actors),
            game_cleared=g.r[0x70] == 15 and g.r[0x88] == 1 and not game_over(g.r),
            transitions=index,
            networks=len(actors),
            deaths=len(death_frames),
            death_frames=death_frames,
            every_frame=bool((show or render or full) and not show_after),
            actions_sha256=action_hash.hexdigest(),
            ram_sha256=hashlib.sha256(g.mem).hexdigest(),
            gate_steps=gate_steps,
            events=events,
            **(info(g.r) | progress_mark(g.r)),
        )
        if result["every_frame"]:
            result["active_rgb565_sha256"] = active_hash.hexdigest()
        if (full or (show and not extra)) and result["game_cleared"]:
            # The last controller decision has already been scored. Keep
            # presenting the actual credit sequence until the next tour starts.
            while passive < 16000:
                g.run(0, 1, 2)
                if g.r[0x70] != 15:
                    break
                if died(g.r) or g.r[0x88] != 1:
                    raise ValueError("Unexpected state during the credits")
                passive += 1
                present()
            # At single-frame resolution the console can spend two frames
            # in mode 1 before mode 3. Do not record a second tour. Verify
            # that the console reaches a playable stage 1 unassisted.
            modes = []
            for offset in range(1, 601):
                mode = int(g.r[0x70])
                if not modes or modes[-1] != mode:
                    modes.append(mode)
                if mode == 6:
                    break
                if mode not in (1, 3, 4, 5) or died(g.r) or game_over(g.r):
                    raise ValueError(f"Unexpected transition after credits: {modes}")
                g.run(0, 1, 2)
            if (g.r[0x70], g.r[0x86], g.r[0x88]) != (6, 0, 1) or died(g.r):
                raise ValueError(f"Next tour did not start: {modes}")
            result["next_tour"] = dict(
                frames_after_movie=offset, modes=modes, **progress_mark(g.r)
            )
        if full:
            result.update(
                menu_frames=menu,
                extra_passive_frames=passive,
                rgb565_frames=menu + frames + passive,
                rgb565_sha256=movie_hash.hexdigest(),
                reference_window=window,
            )
        if show and extra and result["mode"] == 15:
            for _ in range(extra):
                g.run(0, 1, 2)
                show(screen(g))
        return result
    finally:
        g.close()


def compact(result):
    return {k: v for k, v in result.items() if k not in ("events", "gate_steps", "hud")}


def presentation_start(path, level, finale):
    """Only decide which frames to show. The player never sees the index."""
    if path.name != "reperes.npz":
        raise ValueError("Choose the exported visual player for indexed playback")
    directory = path.parent.parent / "evidence"
    run = json.loads((directory / "reperes.json").read_text())
    chapters = json.loads((directory / "chapitres-reperes.json").read_text())
    if (
        digest(path) != run["model_sha256"]
        or run["actions_sha256"] != chapters["source_actions"]
    ):
        raise ValueError("Chapter index does not match the current player")
    title = "Fin de partie et générique" if finale else f"Niveau {level}"
    offsets = {x["title"]: x["step"] for x in chapters["entries"]}
    if title not in offsets:
        raise ValueError("Missing chapter")
    return max(0, offsets[title] - (450 if finale else 0))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("run", type=Path)
    ex.add_argument("model", type=Path)
    ex.add_argument("--proof", type=Path, required=True)
    action = sub.add_parser("play")
    action.add_argument(
        "model", type=Path, nargs="?", default=Path("output/models/reperes.npz")
    )
    action.add_argument("--out", type=Path)
    display = action.add_mutually_exclusive_group()
    display.add_argument("--show", action="store_true")
    display.add_argument(
        "--movie",
        type=Path,
        help="Record active decisions, silent RGB565 source from Snes9x",
    )
    action.add_argument("--render", action="store_true")
    slots = action.add_mutually_exclusive_group()
    slots.add_argument(
        "--full",
        action="store_true",
        help="Include boot, first contact and end credits",
    )
    slots.add_argument("--niveau", type=int, choices=list(range(1, 11)))
    slots.add_argument("--finale", action="store_true")
    action.add_argument("--speed", type=float, default=1.0)
    action.add_argument("--seed", type=int)
    action.add_argument("--limit", type=int, default=55000)
    for option in ("delay", "pause", "hold-at", "hold", "extra"):
        action.add_argument("--" + option, type=int, default=0)
    args = p.parse_args()
    if args.command == "export":
        print(json.dumps(export(args.run, args.model, args.proof)))
        return
    opts = {
        k: v
        for k, v in vars(args).items()
        if k
        not in ("command", "model", "out", "show", "speed", "movie", "niveau", "finale")
    }
    if args.niveau or args.finale:
        if (
            not args.show
            or args.seed is not None
            or args.delay
            or args.pause
            or args.hold
            or args.render
        ):
            p.error(
                "Les chapitres sont disponibles en lecture déterministe avec --show"
            )
        opts["show_after"] = presentation_start(args.model, args.niveau, args.finale)
        if opts["show_after"] >= args.limit:
            p.error("Le chapitre est au-delà de la limite de jeu")
        print(
            "Calcul de la partie depuis le démarrage, sans chargement de sauvegarde…",
            flush=True,
        )
    actors = read_model(args.model)
    if args.movie:
        if args.extra or args.speed != 1.0:
            p.error("Record active gameplay at native speed without extra frames")
        path = args.movie
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".partial.mp4")
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb565le",
            "-video_size",
            "256x224",
            "-framerate",
            "21477272/357366",
            "-i",
            "pipe:0",
            "-an",
            "-filter_threads",
            "1",
            "-vf",
            "scale=512:448:flags=neighbor,format=yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-threads",
            "2",
            "-preset",
            "superfast",
            "-movflags",
            "+faststart",
            str(tmp),
        ]
        h = hashlib.sha256()
        count = 0

        def capture(image):
            nonlocal count
            h.update(image.data)
            encoder.stdin.write(image.data)
            count += 1
            if count % 10000 == 0:
                print(count, "frames", flush=True)

        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            result = play(actors, **opts, show=capture)
            encoder.stdin.close()
            if encoder.wait() or count != result.get("rgb565_frames", result["frames"]):
                raise RuntimeError("Incomplete recording")
        if (
            h.hexdigest()
            != result["rgb565_sha256" if args.full else "active_rgb565_sha256"]
        ):
            raise RuntimeError("Raw frame stream mismatch")
        tmp.replace(path)
        result.update(movie_sha256=digest(path))
    elif args.show:
        from watch import video_command

        if args.speed <= 0:
            p.error("Positive speed required")
        try:
            with subprocess.Popen(
                video_command(args.speed), stdin=subprocess.PIPE
            ) as viewer:
                result = play(
                    actors, **opts, show=lambda image: viewer.stdin.write(image.data)
                )
                viewer.stdin.close()
                if viewer.wait():
                    raise RuntimeError("ffplay failed")
        except (BrokenPipeError, KeyboardInterrupt):
            print("Lecture interrompue.")
            return
    else:
        result = play(actors, **opts)
    result["model_sha256"] = digest(args.model)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        write_json(args.out, result)
    print(json.dumps(compact(result)))


if __name__ == "__main__":
    main()
