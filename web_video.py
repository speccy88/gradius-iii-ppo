"""Build the silent web encodes and the frame map from the full, chaptered recording."""

from argparse import ArgumentParser
from pathlib import Path
import json
import subprocess
import tempfile

from provenance import digest


def probe(path, frames):
    streams = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]
        )
    )["streams"]
    assert len(streams) == 1
    v = streams[0]
    assert int(v["nb_frames"]) == frames and (v["width"], v["height"]) == (256, 224)
    assert abs(float(v["duration"]) - frames * 357366 / 21477272) < 0.01


def make(movie, dest, index, reuse_full=False):
    meta = json.loads(index.read_text())
    if digest(movie) != meta["source_movie_sha256"]:
        raise ValueError("Use the original release movie")
    dest.mkdir(parents=True, exist_ok=True)
    source = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-threads",
        "3",
        "-i",
        str(movie),
        "-map",
        "0:v:0",
        "-map_chapters",
        "-1",
        "-map_metadata",
        "-1",
        "-an",
    ]
    flags = [
        "-fps_mode",
        "passthrough",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "180",
    ]
    scale = "scale=256:224:flags=neighbor,setsar=1"
    full = dest / "run.mp4"
    if not reuse_full:
        with tempfile.TemporaryDirectory() as tmp:
            for iteration in (1, 2):
                subprocess.run(
                    [
                        *source,
                        "-vf",
                        scale,
                        *flags,
                        "-b:v",
                        "268k",
                        "-maxrate",
                        "1250k",
                        "-bufsize",
                        "2500k",
                        "-pass",
                        str(iteration),
                        "-passlogfile",
                        str(Path(tmp) / "pass"),
                        "-movflags",
                        "+faststart",
                        "-f",
                        "mp4",
                        "/dev/null" if iteration == 1 else str(full),
                    ],
                    check=True,
                )
    probe(full, 162913)
    cuts, selector, length = [], [], 0
    for item in meta["excerpts"]:
        start, frames = item["first_source_frame"], item["frames"]
        assert item["summary_start_frame"] == length
        cuts.append(
            [length, start, frames, item["level"] if not item["closing"] else 11]
        )
        selector.append(f"between(n,{start},{start+frames-1})")
        length += frames
    tiny = dest / "highlights.mp4"
    filters = "select='" + "+".join(selector) + "',setpts=N*357366/21477272/TB," + scale
    subprocess.run(
        [
            *source,
            "-vf",
            filters,
            *flags,
            "-crf",
            "15",
            "-movflags",
            "+faststart",
            str(tiny),
        ],
        check=True,
    )
    probe(tiny, length)
    (dest / "cuts.json").write_text(json.dumps(cuts) + "\n")
    print("Verified both encodes, including", length, "highlight frames")


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--movie", type=Path, default=Path("output/Gradius-III-reperes.mp4"))
    p.add_argument("--dest", type=Path, default=Path("docs/media"))
    p.add_argument(
        "--index", type=Path, default=Path("output/evidence/highlights.json")
    )
    p.add_argument("--reuse-full", action="store_true")
    a = p.parse_args()
    make(a.movie, a.dest, a.index, a.reuse_full)
