"""Index the silent, uninterrupted verification movie without re-encoding it."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

FPS = Fraction(21477272, 357366)


def time_ms(decision, menu_frames=0):
    return round((4000 * decision + 1000 * menu_frames) / FPS)


def stage_entries(run, restart=0):
    initial = dict(step=restart, stage_index=0, score=0, spare=2, title="Niveau 1")
    if restart:
        credit = next(e for e in reversed(run["events"]) if e["step"] <= restart)
        if credit["mode"] != 15 or credit["loop_byte"] != 1:
            raise ValueError("Missing first credits before second tour")
        initial.update(score=credit["score"], spare=credit["spare"])
    rows = [initial]
    numbers = {0: 1}
    for e in run["events"]:
        if e["step"] <= restart:
            continue
        stage = e["stage_index"]
        if e["loop_byte"] > int(bool(restart)) or (stage == 0 and len(rows) > 1):
            break
        if stage == rows[-1]["stage_index"]:
            continue
        if stage == 14:
            title = "Zone bonus"
        elif stage in numbers:
            title = f"Niveau {numbers[stage]} · retour"
        else:
            numbers[stage] = len(numbers) + 1
            title = f"Niveau {numbers[stage]}"
        rows.append(
            dict(
                step=e["step"],
                stage_index=stage,
                score=e["score"],
                spare=e["spare"],
                # Stage IDs are internal identifiers. The observed order includes 3,5,6,4.
                title=title,
            )
        )
    if restart:
        for row in rows:
            row["title"] = "Difficile · " + row["title"]
    return rows


def inspect_file(movie, expected, hashes=False):
    data = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames,duration:chapter=start_time,end_time:chapter_tags=title",
                "-of",
                "json",
                str(movie),
            ]
        )
    )
    videos = [s for s in data["streams"] if s["codec_type"] == "video"]
    if len(videos) != 1 or any(s["codec_type"] == "audio" for s in data["streams"]):
        raise ValueError("Expected one silent video")
    v = videos[0]
    if (
        int(v["nb_frames"]) != expected
        or abs(float(v["duration"]) - expected / FPS) > 0.002
    ):
        raise ValueError("The video's frame count or duration disagrees with the run")
    if hashes:
        data["stream_hash"] = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(movie),
                "-map",
                "0:v:0",
                "-c",
                "copy",
                "-f",
                "hash",
                "-hash",
                "sha256",
                "-",
            ],
            text=True,
        ).strip()
        with movie.open("rb") as f:
            data["file_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    return data


def extra_frames(run):
    if "extra_passive_frames" in run:
        return run["extra_passive_frames"]
    return 4 * run.get("extra_passive_decisions", 0)


def chapter_data(run, final=None, restart=0):
    total = run["steps"] + Fraction(extra_frames(run), 4)
    menus = run.get("menu_frames", 0)
    items = stage_entries(run)
    if restart:
        first = next(e["step"] for e in run["events"] if e["loop_byte"] == 1)
        if not (items[-1]["step"] < first < restart < (final or total)):
            raise ValueError("Invalid chronology of the two tours")
        items.append(dict(step=first, title="Premier générique"))
        items.extend(stage_entries(run, restart))
    if final is not None:
        if not 0 < final < total:
            raise ValueError("Final chapter must begin within the recorded video")
        items = [entry for entry in items if entry["step"] < final]
        items.append(dict(step=final, title="Fin de partie et générique"))
    lines = [";FFMETADATA1", "title=Gradius III • Partie continue du joueur PPO"]
    if menus:
        items.insert(0, dict(title="Démarrage et menus", step=None))
    for i, row in enumerate(items):
        row["ms"] = time_ms(row["step"], menus) if row["step"] is not None else 0
        next_step = items[i + 1]["step"] if i + 1 < len(items) else total
        lines.extend(
            [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={row['ms']}",
                f"END={time_ms(next_step,menus)}",
                f"title={row['title']}",
            ]
        )
    return items, "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument(
        "--ending", type=int, help="Visually confirmed first decision of the ending"
    )
    p.add_argument("--restart", type=int, default=0, help="End of the first credits")
    p.add_argument(
        "--publish-run",
        type=Path,
        help="Bind a copy of the recording report to the remuxed movie",
    )
    args = p.parse_args()
    run = json.loads(args.run.read_text())
    entries, metadata = chapter_data(run, args.ending, args.restart)
    expected = run.get("menu_frames", 0) + 4 * run["steps"] + extra_frames(run)
    before = inspect_file(args.video, expected, True)
    if args.publish_run and run.get("movie_sha256") != before["file_sha256"]:
        raise ValueError("This recording report belongs to a different film")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as dr:
        meta = Path(dr) / "metadata.txt"
        meta.write_text(metadata)
        movie = Path(dr) / "movie.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(args.video),
                "-f",
                "ffmetadata",
                "-i",
                str(meta),
                "-map",
                "0:v:0",
                "-map_metadata",
                "1",
                "-map_chapters",
                "1",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(movie),
            ],
            check=True,
        )
        after = inspect_file(movie, expected, True)
        if before["stream_hash"] != after["stream_hash"]:
            raise ValueError("Encoded video changed")
        for entry, chapter in zip(entries, after["chapters"], strict=True):
            if (
                chapter["tags"]["title"] != entry["title"]
                or abs(float(chapter["start_time"]) * 1000 - entry["ms"]) > 1
            ):
                raise ValueError("Chapter mismatch")
        movie.replace(args.out)
    result = dict(source_actions=run["actions_sha256"], entries=entries, video=after)
    args.index.parent.mkdir(exist_ok=True, parents=True)
    args.index.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    if args.publish_run:
        run.update(
            pre_chapters_sha256=before["file_sha256"], movie_sha256=after["file_sha256"]
        )
        args.publish_run.parent.mkdir(exist_ok=True, parents=True)
        args.publish_run.write_text(json.dumps(run, indent=2))
    print(f"{len(entries)} chapters, {expected} frames, identical encoded stream")


if __name__ == "__main__":
    main()
