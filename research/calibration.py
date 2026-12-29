"""Recreate the button experiment and record raw emulator output.

Run from the repository root with the game's virtual environment.
The short inputs below are a calibration fixture and never enter PPO.
"""
import json
from pathlib import Path
import struct
import sys
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from game import Game, UP, LEFT, B, Y, A, score


def save(path, rgb):
    """Write the complete 256 x 224 RGB buffer as a lossless PNG."""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data +
                struct.pack(">I", zlib.crc32(kind + data)))
    h, w, c = rgb.shape
    assert (h, w, c) == (224, 256, 3)
    data = b"".join(b"\0" + line.tobytes() for line in rgb)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" +
        chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
        chunk(b"IDAT", zlib.compress(data, 9)) + chunk(b"IEND", b"")
    )


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    g = Game()
    measurements = {}

    def record(name):
        measurements[name] = dict(meter=g.r[0xB0], weapon=g.r[0xB4], score=score(g.r))
        save(folder / f"{name}.png", g.rgb())

    try:
        g.run(UP | LEFT | B | Y, 40, 0)
        g.run(LEFT | B | Y, 60, 0)
        g.run(B | Y, 1036, 1)
        record("ready")
        same = g.save()
        g.run(Y, 8, 1)
        record("button-y")
        g.load(same)
        g.run(A, 8, 1)
        record("button-a")
        assert measurements["button-y"]["meter"] == 2
        assert measurements["button-y"]["weapon"] == 0
        assert measurements["button-a"]["meter"] == 0
        assert measurements["button-a"]["weapon"] == 11
    finally:
        g.close()
    text = json.dumps(measurements, indent=2)
    (folder / "calibration.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "tmp/calibration"))
