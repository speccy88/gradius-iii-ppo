"""Build the English report and verify the measurements and PDF."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ICI = Path(__file__).resolve().parent


def executer(*commande):
    print("+", " ".join(str(x) for x in commande), flush=True)
    subprocess.run(commande, cwd=ICI, check=True)


def main():
    if not shutil.which("tectonic"):
        raise SystemExit("Install Tectonic and run again.")
    # UTC release date, overridable through the environment.
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1798502400")
    executer(sys.executable, "figures.py")
    executer("tectonic", "--keep-logs", "--keep-intermediates", "main.tex")
    journal = (ICI / "main.log").read_text(encoding="utf-8", errors="replace")
    problemes = re.findall(
        r"(?m)^(?:!|Overfull|Underfull|Missing character|(?:LaTeX|Package [^ ]+) Warning:).*",
        journal,
    )
    if problemes:
        raise SystemExit("\n".join(problemes))
    executer(sys.executable, "verify.py", "main.pdf")
    executer(sys.executable, "compact.py")
    print("Verified report.pdf")


if __name__ == "__main__":
    main()
