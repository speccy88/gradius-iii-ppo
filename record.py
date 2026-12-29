"""Record a silent run with the actual emulator frames generated at inference."""

from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import numpy as np
from evaluate import play, policy, compact
from game import progress_mark, score, died


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--extra",
        type=int,
        default=0,
        help="Additional passive decisions such as credits",
    )
    ap.add_argument("--limit", type=int)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument(
        "--boot", action="store_true", help="Include the 4,000 power-on and menu frames"
    )
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument(
        "--snapshot-every",
        type=int,
        default=0,
        help="Interval in decisions, zero disables",
    )
    ap.add_argument("--preset", default="veryfast")
    args = ap.parse_args()
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial.mp4")
    s = args.scale
    command = [
        "ffmpeg",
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
        "-vf",
        f"scale={256*s}:{224*s}:flags=neighbor,format=yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-threads",
        str(args.threads),
        "-preset",
        args.preset,
        "-an",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    skills, meta = policy(args.model, args.limit)
    buf = np.empty((224, 256), np.uint16)
    snapshots = []
    death_frames = []
    exploding = False
    raw_screen = hashlib.sha256()
    if args.snapshot_every:
        out.with_suffix("").mkdir(parents=True, exist_ok=True)

    def capture_menu(i, g, pad):
        if not g.bridge.screen(buf.ctypes.data):
            raise RuntimeError(f"No framebuffer on menu frame {i}")
        raw_screen.update(buf.data)
        proc.stdin.write(buf.data)

    def capture(i, g, pad):
        nonlocal exploding
        if not g.bridge.screen(buf.ctypes.data):
            raise RuntimeError("no framebuffer")
        raw_screen.update(buf.data)
        proc.stdin.write(buf.data)
        if died(g.r) and not exploding:
            death_frames.append(i)
        exploding = died(g.r)
        if args.snapshot_every and i % (4 * args.snapshot_every) == 0:
            from PIL import Image

            Image.fromarray(g.rgb()).save(out.with_suffix("") / f"{i//4:06d}.png")
            snapshots.append(dict(step=i // 4, score=score(g.r), **progress_mark(g.r)))
        if i % 6000 == 0:
            print(f"Captured {i} frames", flush=True)

    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        result = play(
            skills,
            meta,
            limit=args.limit,
            render=2,
            each_frame=capture,
            extra=args.extra,
            menu_frame=capture_menu if args.boot else None,
        )
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed")
    tmp.replace(out)
    if args.snapshot_every:
        (out.with_suffix("") / "snapshots.json").write_text(
            json.dumps(snapshots, indent=2)
        )
    result["death_frames"] = death_frames
    result["menu_frames"] = 4000 if args.boot else 0
    result["extra_passive_decisions"] = args.extra
    result["rgb565_frames"] = result["menu_frames"] + 4 * (result["steps"] + args.extra)
    result["rgb565_sha256"] = raw_screen.hexdigest()
    out.with_suffix(".json").write_text(json.dumps(result, indent=2))
    print(json.dumps(compact(result)))


if __name__ == "__main__":
    main()
