"""Copy a matching, privately supplied game image into the ignored local directory."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile
from game import HASH, ROOT

FILE = ROOT / "local/gradius3.smc"
SIZE = 512 * 1024


def normalize(data):
    """Use the same 512-byte copier metadata as the recorded input."""
    if len(data) not in (SIZE, SIZE + 512):
        return None
    header = bytearray(512)
    header[0:2] = (SIZE // 8192).to_bytes(2, "little")
    header[8:11] = bytes((0xAA, 0xBB, 0x04))
    normalized = bytes(header) + data[-SIZE:]
    if hashlib.sha256(normalized).hexdigest() == HASH:
        return normalized
    return None


def read(source):
    if source.suffix.lower() == ".zip":
        with ZipFile(source) as z:
            for member in z.infolist():
                if member.file_size not in (
                    SIZE,
                    SIZE + 512,
                ) or not member.filename.lower().endswith((".smc", ".sfc")):
                    continue
                data = normalize(z.read(member))
                if data is not None:
                    return data
    elif source.stat().st_size in (SIZE, SIZE + 512):
        data = normalize(source.read_bytes())
        if data is not None:
            return data
    raise ValueError("This experiment needs the matching game image. See game.HASH.")


def prepare(source):
    data = read(source)
    if FILE.is_file():
        if FILE.read_bytes() != data:
            raise FileExistsError(
                "An existing local game image differs. It was left unchanged."
            )
    else:
        FILE.parent.mkdir(parents=True, exist_ok=True)
        with FILE.open("xb") as f:
            f.write(data)
        FILE.chmod(0o600)
    print("Game image verified. Local copies stay out of Git.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "source",
        type=Path,
        nargs="?",
        default=FILE,
        help="Personal .sfc, .smc or a ZIP containing that image",
    )
    prepare(p.parse_args().source)
