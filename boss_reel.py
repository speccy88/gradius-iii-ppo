"""Cut ten three-second encounters and the closing message from the audited movie."""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from chapters import FPS
from provenance import digest


def reel(movie, dest):
    expected = json.loads(Path("output/evidence/reperes.json").read_text())[
        "movie_sha256"
    ]
    if digest(movie) != expected:
        raise ValueError("Use the original chaptered recording")
    dest.parent.mkdir(parents=True, exist_ok=True)
    centers = [2120, 5320, 9700, 14330, 17330, 22050, 24020, 25350, 33430, 37200]
    offsets = [4341 + 4 * t - 1 - 90 for t in centers] + [162913 - 210]
    with TemporaryDirectory() as tmp:
        files = []
        for i, start in enumerate(offsets):
            name = f"clip{i:02}.mp4"
            args = [
                "ffmpeg",
                "-v",
                "error",
                "-threads",
                "2",
                "-ss",
                f"{float((start-.2)/FPS):.8f}",
                "-i",
                str(movie),
                "-map",
                "0:v:0",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-an",
                "-frames:v",
                "180",
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-bf",
                "0",
                "-crf",
                "16",
                "-preset",
                "fast",
                "-video_track_timescale",
                str(FPS.numerator),
                str(Path(tmp) / name),
            ]
            subprocess.run(args, check=True)
            files.append(f"file '{name}'\nduration {float(180/FPS):.9f}\n")
        manifest = Path(tmp) / "chapters.txt"
        manifest.write_text("".join(files))
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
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
                str(dest),
            ],
            check=True,
        )
    streams = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(dest)]
        )
    )["streams"]
    assert len(streams) == 1 and int(streams[0]["nb_frames"]) == 11 * 180
    print(streams[0]["duration"], "seconds of silent video")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("movie", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    reel(a.movie, a.out)
