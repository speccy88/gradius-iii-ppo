"""Short silent excerpts from the verified visual run, with its live switch measurement.

Snes9x provides every gameplay frame. The overlays show post-hoc measurements
from the independent frontend and are never fed back to the model.
"""

import argparse
from bisect import bisect_left
from functools import lru_cache
from html import escape
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from chapters import FPS, stage_entries, inspect_file
from provenance import digest
from verify_result import ORDER, require

PANEL, HEIGHT = 464, 720
MAX_LIGHT = 64 * 187
NAVY = "#09192D"
CARD = "#132942"
AQUA = "#63EAD1"
WHITE = "#F6FAFF"
GRAY = "#B7CBE4"
AMBER = "#FFC26F"
RATE = "21477272/357366"


def format_number(x):
    return f"{x:,}"


def stamp(offset):
    m, s = divmod(int(offset / FPS), 60)
    return f"{m:02d}:{s:02d}"


def card(level, actor, test, offset, results):
    """Render only the data panel. It contains no game artwork."""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{PANEL}" height="{HEIGHT}">'
    ]

    def box(x, y, w, h, fill, r=0):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" rx="{r}"/>'
        )

    def text(x, y, label, size, color=WHITE, bold=False, font="Arial", spacing=0):
        label = escape(str(label))
        parts.append(
            f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" letter-spacing="{spacing}">{label}</text>'
        )

    box(0, 0, PANEL, HEIGHT, NAVY)
    for j, h in enumerate([7, 17, 28, 13, 20]):
        box(18 + 8 * j, 65 - h, 5, h, AQUA)
    text(74, 64, "GRADIUS III    /    PPO", 20, AQUA, True, spacing=1.35)
    box(18, 94, 408, 2, "#263F5C")
    if actor is None:
        text(18, 161, "FIRST LOOP COMPLETE", 21, GRAY, True, spacing=1.1)
        for j in range(10):
            box(18 + 41 * j, 189, 34, 6, AQUA)
        text(18, 298, format_number(results["score"]), 68, WHITE, True, "Trebuchet MS")
        text(20, 338, "POINTS", 19, AQUA, True, spacing=1.5)
        text(18, 435, "All ten stages cleared", 32, WHITE, True, "Trebuchet MS")
        text(18, 481, "No lives lost", 28, WHITE)
        text(18, 529, "One continuous run", 24, GRAY)
    else:
        text(18, 153, f"STAGE  {level:02d}   /   10", 21, GRAY, True, spacing=1.2)
        for j in range(10):
            box(
                18 + 41 * j,
                176,
                34,
                6,
                AQUA if j + 1 == level else "#267E76" if j < level else "#223B58",
            )
        text(18, 258, f"Network {actor+1:04d}", 47, WHITE, True, "Trebuchet MS")
        text(18, 309, "The green box marks the", 24, GRAY)
        text(18, 342, "8 × 8 pixels being measured.", 24, GRAY)
        box(14, 378, 416, 195, CARD, 14)
        text(34, 417, "TILE BRIGHTNESS", 17, AQUA, True, spacing=1.1)
        box(34, 441, 376, 19, "#304862", 3)
        box(34, 500, 15, 3, AMBER)
        level_pct = f"{50*test['twice_threshold']/MAX_LIGHT:.1f}"
        text(59, 508, "Threshold  " + level_pct + "%", 21, AMBER, True)
        text(
            34,
            545,
            "Switch when brighter"
            if test["sign"] > 0
            else "Switch when darker",
            22,
            WHITE,
        )
    box(18, 600, 408, 2, "#263F5C")
    text(18, 647, "Excerpt at " + stamp(offset) + " in the full run", 22, AQUA, True)
    text(18, 686, "Real time    ·    Apple M2 CPU", 20, GRAY)
    parts.append("</svg>")
    svg = "".join(parts).encode()
    png = subprocess.check_output(["rsvg-convert"], input=svg)
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            "pipe:0",
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        input=png,
    )
    return np.frombuffer(raw, np.uint8).reshape(HEIGHT, PANEL, 3)


def bar(panel, value, twice_threshold):
    image = panel.copy()
    if value is not None:
        end = round(376 * value / MAX_LIGHT)
        image[441:460, 34 : 34 + end] = [99, 234, 209]
    indicator = 34 + round(376 * twice_threshold / (2 * MAX_LIGHT))
    image[433:468, indicator - 2 : indicator + 2] = [255, 194, 111]
    return image


def choose(a, b, audit, duration=90, focus=0.46):
    """Prefer readable switches and activity inside a level, measured on the recording."""
    gates = audit["gate_steps"]
    events = audit["exits"]
    best = None
    for start in range(a + 45, b - duration - 35, 5):
        lo = bisect_left(gates, start + 1)
        hi = bisect_left(gates, start + duration)
        if hi <= lo or hi >= len(events):
            continue
        contrasts = [abs(e["boundary"] - e["previous_extreme"]) for e in events[lo:hi]]
        gain = events[hi]["score"] - events[lo]["score"]
        grade = (
            0.7 * min(1, gain / 2000)
            + min(1, sum(contrasts) / (2200 * len(contrasts)))
            - 0.25 * abs(hi - lo - 3)
            - 2 * abs((start - a) / (b - a) - focus)
        )
        if best is None or grade > best[0]:
            best = (grade, start)
    if best is None:
        raise ValueError("No suitable switch sequence")
    return best[1]


def render(movie, outfile, start, count, level, audit, recording, closing=False):
    offset = (
        recording["menu_frames"] + 4 * start
        if not closing
        else recording["rgb565_frames"] - count
    )
    gates, samples = audit["gate_steps"], audit["brightness"]
    current = None
    runs = []
    indices = []
    for i in range(count):
        k = bisect_left(gates, start + i // 4 + 1) if not closing else None
        if not runs or current != k:
            runs.append([k, i, i])
        runs[-1][2] = i
        current = k
        indices.append(k)
    layers = [
        "[0:v]setpts=PTS-STARTPTS",
        "scale=768:672:flags=neighbor",
        "setsar=1",
        "pad=816:720:24:24:color=0x09192D",
    ]
    for k, first, last in runs:
        if k is None:
            continue
        y, x = divmod(audit["exits"][k]["tile"], 32)
        for extra, color, width in [(6, "0x061829", 3), (4, "0x63EAD1", 4)]:
            layers.append(
                f"drawbox=x={24+x*24-extra}:y={24+y*24-extra}:w={24+2*extra}:h={24+2*extra}:color={color}:t={width}:enable='between(n,{first},{last})'"
            )
    filters = (
        ",".join(layers)
        + "[game];[1:v]setpts=PTS-STARTPTS,format=yuv420p[panel];[game][panel]hstack=inputs=2:shortest=1[v]"
    )
    # Start a fraction of a frame early to keep the intended first presentation timestamp.
    args = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-filter_complex_threads",
        "1",
        "-threads",
        "2",
        "-ss",
        f"{float((offset-0.25)/FPS):.9f}",
        "-i",
        str(movie),
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-framerate",
        RATE,
        "-video_size",
        f"{PANEL}x{HEIGHT}",
        "-i",
        "pipe:0",
        "-filter_complex",
        filters,
        "-map",
        "[v]",
        "-frames:v",
        str(count),
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-video_track_timescale",
        str(FPS.numerator),
        str(outfile),
    ]

    @lru_cache(maxsize=10)
    def panel_for(k):
        return card(
            level, k, audit["exits"][k] if k is not None else None, offset, recording
        )

    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for i, k in enumerate(indices):
            frame = panel_for(k)
            if k is not None:
                last_measurement = start + (i + 1) // 4
                begin = gates[k - 1] if k else 0
                value = (
                    samples[last_measurement - 1] if last_measurement > begin else None
                )
                frame = bar(frame, value, audit["exits"][k]["twice_threshold"])
            proc.stdin.write(frame.data)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Excerpt rendering failed")
    return dict(
        level=level,
        closing=closing,
        first_source_frame=offset,
        frames=count,
        switches=[
            dict(network_index=k, first_frame=first, last_frame=last)
            for k, first, last in runs
            if k is not None
        ],
    )


def scenes(recording, audit):
    """Produce the ten excerpts, the last playable sequence and the ending."""
    require(recording["game_cleared"] and not recording["deaths"], "Missing win")
    require(recording["extra_passive_frames"] >= 300, "Credits missing")
    for key in (
        "actions_sha256",
        "model_sha256",
        "rgb565_sha256",
        "gate_steps",
        "score",
        "steps",
    ):
        require(audit[key] == recording[key], "Recordings differ at " + key)
    require(len(audit["brightness"]) == recording["steps"], "Missing observations")
    levels = stage_entries(recording)
    require([e["stage_index"] for e in levels] == ORDER, "Missing level")
    last = next(e["step"] for e in recording["events"] if e["loop_byte"] == 1)
    boundaries = [e["step"] for e in levels] + [last]
    # Choose only the excerpts in the finished recording. These choices have
    # no influence on the PPO policy, the selectors or the measured results.
    focus = (0.29, 0.48, 0.62, 0.66, 0.35, 0.61, 0.43, 0.68, 0.62, 0.49)
    plan = []
    for i, (a, b) in enumerate(zip(boundaries, boundaries[1:])):
        # In the maze and fortress, keep the actual tunnels in view.
        if i in (6, 8):
            scene = 20 if i == 6 else 36
            events = [e for e in recording["events"] if a <= e["step"] < b]
            a = next(e["step"] for e in events if e["scene"] == scene)
            b = next(e["step"] for e in events if e["step"] > a and e["scene"] != scene)
        start = choose(a, b, audit, focus=focus[i])
        plan.append((start, 360, i + 1, False))
    plan.extend([(last - 148, 360, 10, False), (0, 300, 10, True)])
    return plan


def join(clips, outfile, counts):
    manifest = clips[0].parent / "clips.txt"
    manifest.write_text(
        "".join(
            f"file '{clip.name}'\nduration {float(count / FPS):.9f}\n"
            for clip, count in zip(clips, counts, strict=True)
        )
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "1",
            "-i",
            str(manifest),
            "-map",
            "0:v:0",
            "-c",
            "copy",
            "-an",
            "-movflags",
            "+faststart",
            str(outfile),
        ],
        check=True,
    )
    media = inspect_file(outfile, sum(counts))
    v = media["streams"][0]
    require((v["width"], v["height"]) == (1280, 720), "Bad output dimensions")
    return media


def main():
    parser = argparse.ArgumentParser()
    for key, name in (
        ("movie", "Gradius-III-reperes.mp4"),
        ("recording", "evidence/reperes.json"),
        ("audit", "evidence/audit-reperes.json"),
        ("out", "Gradius-III-highlights.mp4"),
        ("index", "evidence/highlights.json"),
    ):
        parser.add_argument("--" + key, type=Path, default=Path("output") / name)
    args = parser.parse_args()
    recording = json.loads(args.recording.read_text())
    audit = json.loads(args.audit.read_text())
    require(digest(args.movie) == recording["movie_sha256"], "Different source film")
    require(args.out.resolve() != args.movie.resolve(), "Would overwrite original")
    items = []
    clips = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as folder:
        for i, (start, count, level, closing) in enumerate(scenes(recording, audit)):
            clip = Path(folder) / f"segment-{i:02d}.mp4"
            item = render(
                args.movie, clip, start, count, level, audit, recording, closing
            )
            item["summary_start_frame"] = sum(e["frames"] for e in items)
            items.append(item)
            clips.append(clip)
            print(level, item["first_source_frame"], len(item["switches"]), flush=True)
        outfile = Path(folder) / "summary.mp4"
        media = join(clips, outfile, [item["frames"] for item in items])
        outfile.replace(args.out)
    result = dict(
        source_movie_sha256=recording["movie_sha256"],
        source_actions=recording["actions_sha256"],
        movie_sha256=digest(args.out),
        frame_rate=RATE,
        excerpts=items,
        video=media,
    )
    args.index.parent.mkdir(parents=True, exist_ok=True)
    args.index.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(result["movie_sha256"], media["streams"][0]["duration"])


if __name__ == "__main__":
    main()
