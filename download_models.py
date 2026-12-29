"""Download released weights with integrity checks, using only the Python standard library."""

import argparse
import hashlib
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
BASE = "https://huggingface.co/charlie88agent/gradius-iii-ppo/resolve/main/"
FILES = {
    name: sha
    for sha, name in (
        line.split() for line in (ROOT / "models.sha256").read_text().splitlines()
    )
}


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def get(name, folder):
    expected = FILES[name]
    path = folder / name
    if path.exists():
        if checksum(path) != expected:
            raise FileExistsError(f"{path} differs from the release. Kept unchanged.")
        print("Already verified", name)
        return
    temp = None
    try:
        request = Request(
            BASE + quote(name), headers={"User-Agent": "gradius-iii-ppo/1.0"}
        )
        with urlopen(request, timeout=120) as remote, NamedTemporaryFile(
            dir=folder, delete=False
        ) as fh:
            temp = Path(fh.name)
            shutil.copyfileobj(remote, fh)
        if checksum(temp) != expected:
            raise ValueError("Checksum mismatch for " + name)
        path.hardlink_to(temp)
        print("Verified", name)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "files", nargs="*", help="Names listed in models.sha256, default reperes.npz"
    )
    p.add_argument(
        "--all", action="store_true", help="Get all inference and training checkpoints"
    )
    p.add_argument("--dir", type=Path, default=ROOT / "output/models")
    a = p.parse_args()
    if a.all and a.files:
        p.error("Choose filenames or --all")
    if set(a.files) - FILES.keys():
        p.error("Available files are " + ", ".join(FILES))
    a.dir.mkdir(exist_ok=True, parents=True)
    for fname in FILES if a.all else (a.files or ["reperes.npz"]):
        get(fname, a.dir)
