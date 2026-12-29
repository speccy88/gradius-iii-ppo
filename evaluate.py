"""Independent evaluation from power-on. No state restores, training or lookahead."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
from game import game_over, Game, score, died, progress_mark
from actor import obs, predict, pick, pad, info
from campaign import load_start, skill_path, read_skill


@dataclass(frozen=True)
class Credits:
    """No input while the ending plays. Never restore or edit the game."""

    duration: int
    expected_score: int
    before: str
    after: str

    def verify(self, g, t):
        r = g.r
        if r[0x70] != 15 or r[0x88] != 1 or score(r) != self.expected_score:
            raise ValueError("Expected the first ending, outside gameplay")
        if t in (0, self.duration):
            expected = self.before if t == 0 else self.after
            if hashlib.sha256(g.mem).hexdigest() != expected:
                raise ValueError("Console diverged at the credits boundary")


def paired_policy(path):
    spec = json.loads(path.read_text())
    if spec.get("format") != "gradius-two-loops-v1":
        raise ValueError("Unknown policy format")

    def read(item):
        filename = item["name"]
        if Path(filename).name != filename or not filename.endswith(".npz"):
            raise ValueError("Expected a local NPZ filename")
        model = path.with_name(filename)
        with model.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
                raise ValueError("Unexpected policy hash")
        networks, _ = policy(model)
        if sum(n for _, n in networks) != item["decisions"]:
            raise ValueError("Policy length mismatch")
        return networks

    gap = Credits(**spec["credits"])
    if not 0 < gap.duration <= 3000:
        raise ValueError("Unexpected credits duration")
    return [*read(spec["first"]), (gap, gap.duration), *read(spec["second"])], None


def policy(path, limit=None):
    if path.is_dir():
        dr = load_start(path)
        skills = [read_skill(skill_path(path, i)) for i in range(len(dr["skills"]))]
        if not skills:
            raise ValueError("No experts trained yet")
        return skills, dr["skills"]
    if path.suffix == ".json":
        return paired_policy(path)
    if path.suffix == ".pt":
        from ppo import PPO

        m = PPO()
        m.load(path)
        return [(m.weights(), limit or 1500)], None
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            if "gates" in z:
                raise ValueError(
                    "Visual policy: use reperes.py play instead of evaluate.py"
                )
            if "lengths" in z:
                weights = [z[f"w{i}"] for i in range(6)]
                return [
                    ([w[k] for w in weights], int(length))
                    for k, length in enumerate(z["lengths"])
                ], None
    w, n = read_skill(path)
    return [(w, limit or n)], None


def control(skills):
    for i, (w, n) in enumerate(skills):
        for t in range(n):
            yield i, w, t, n


def play(
    skills,
    meta=None,
    seed=None,
    limit=None,
    render=0,
    frames=None,
    delay=0,
    pause=0,
    temperature=1,
    save_trace=None,
    extra=0,
    each_frame=None,
    show_after=0,
    menu_frame=None,
    hold_at=0,
    hold=0,
):
    if (
        min(hold_at, hold) < 0
        or bool(hold_at) != bool(hold)
        or (hold and (each_frame or frames))
    ):
        raise ValueError(
            "A held previous input needs a step and duration, without capture"
        )
    g = Game(render=render, delay=delay, boot=menu_frame is None)
    if menu_frame is not None:
        g.boot(delay, capture=menu_frame)
    p = 0
    r = g.r
    rng = np.random.default_rng(seed)
    total = sum(n for _, n in skills)
    limit = min(limit or total, total)
    checkpoints = []
    deaths = []
    divergences = []
    events = []
    pad_hash = hashlib.sha256()
    history = []
    if pause:
        g.run(0, pause, render)
    was = False
    if frames:
        frames(0, g)

    def state():
        return dict(step=step, **(info(r) | progress_mark(r)))

    for step, (i, w, t, n) in enumerate(control(skills), 1):
        if step == hold_at:
            g.run(p, hold, render)
        before = (r[0x70], r[0x86], r[0x88], r[0xB0], r[0x7C], r[0x72], r[0x96])
        if isinstance(w, Credits):
            w.verify(g, t)
            p = 0
        else:
            z = predict(w, obs(g, p, t))
            p = pad(
                pick(
                    z if seed is None else z / temperature,
                    None if seed is None else rng.random(4),
                )
            )
        pad_hash.update(int(p).to_bytes(2, "little"))
        if each_frame and step <= show_after:
            g.run(p, 4, 0)
        elif each_frame:
            for sub in range(4):
                g.run(p, 1, 2)
                each_frame((step - 1) * 4 + sub + 1, g, p)
        else:
            g.run(p, 4, render if not frames else max(1, render))
        if frames:
            frames(step, g)
        if isinstance(w, Credits) and t + 1 == n:
            w.verify(g, n)
        if died(r) and not was:
            deaths.append(state())
        was = died(r)
        after = (r[0x70], r[0x86], r[0x88], r[0xB0], r[0x7C], r[0x72], r[0x96])
        if after != before:
            events.append(state() | {"aux": list(after)})
        if step % 1500 == 0 or step == limit:
            checkpoints.append(state())
        if t == n - 1 and meta and (meta[i]["end"] != info(r) or meta[i]["prev"] != p):
            divergences.append(i)
        if save_trace:
            history.append(
                [i, t, p, score(r), r[0x20A], r[0x20E], int(was), *r[0x70:0x100]]
            )
        if step >= limit or game_over(r):
            break
    result = dict(
        seed=seed,
        delay=delay,
        pause=pause,
        temperature=temperature,
        steps=step,
        first_death=deaths[0]["step"] if deaths else None,
        deaths=len(deaths),
        divergences=divergences,
        checkpoints=checkpoints,
        events=events,
        actions_sha256=pad_hash.hexdigest(),
        ram_sha256=hashlib.sha256(g.mem).hexdigest(),
        **(info(r) | progress_mark(r)),
    )
    if save_trace:
        np.savez_compressed(save_trace, rows=np.array(history, np.int32))
    if hold:
        result.update(hold_at=hold_at, hold=hold, hold_applied=step >= hold_at)
    for k in range(extra):
        if each_frame:
            for sub in range(4):
                g.run(0, 1, 2)
                each_frame((step + k) * 4 + sub + 1, g, 0)
        else:
            g.run(0, 4, 1)
        if frames:
            frames(step + k + 1, g)
    g.close()
    return result


def compact(result):
    return {
        k: v
        for k, v in result.items()
        if k not in ("events", "checkpoints", "hud", "divergences")
    } | {"different_segments": len(result["divergences"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--delay", type=int, default=0)
    ap.add_argument("--pause", type=int, default=0)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--full-render", action="store_true")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--snapshots", type=Path)
    ap.add_argument("--trace", type=Path)
    ap.add_argument("--extra", type=int, default=0)
    args = ap.parse_args()
    if args.snapshots:
        args.snapshots.mkdir(exist_ok=True, parents=True)

    def frames(step, g):
        if step % args.every == 0:
            from PIL import Image

            Image.fromarray(g.rgb()).save(args.snapshots / f"{step:06d}.png")

    result = play(
        *policy(args.model, args.limit),
        seed=args.seed,
        limit=args.limit,
        render=2 if args.full_render else 0,
        frames=frames if args.snapshots else None,
        delay=args.delay,
        pause=args.pause,
        temperature=args.temperature,
        save_trace=args.trace,
        extra=args.extra,
    )
    print(json.dumps(compact(result)))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
