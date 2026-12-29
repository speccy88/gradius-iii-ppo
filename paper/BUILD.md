# Reinforcement Learning in Gradius III

**Frédérick Blais · Revised English edition · December 2026**

[Read the report](https://speccy88.github.io/gradius-iii-ppo/Gradius-III-PPO.pdf) · [Annotated run](https://speccy88.github.io/gradius-iii-ppo/) · [Models](https://huggingface.co/charlie88agent/gradius-iii-ppo) · [Experimental protocol](https://github.com/speccy88/gradius-iii-ppo/blob/main/research/REPRODUCTION.md)

This project builds the 45-page report from local measurements, artwork and screenshots. No game, emulator, model weights or training run is required. The published report describes a fixed start. Recovery after a change in effective inputs remains unverified.

## Compile with the supplied figures

Install [Tectonic](https://tectonic-typesetting.github.io/) (tested with 0.17.0). From the directory containing `main.tex`, run

```sh
tectonic --keep-logs --keep-intermediates main.tex
```

The output is `main.pdf`. Tectonic may fetch TeX packages on the first run. The clickable frame annotations use XeTeX specials. References are included in the manuscript.

## Rebuild and verify the release

The full build was tested with Python 3.12.13 on macOS.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python build.py
```

The script regenerates 44 figures, compiles the manuscript, checks the TeX log and runs numerical and document checks. It creates `report.pdf` by removing redundant objects. It compares text, metadata, bookmarks, annotations and every rendered page at 115 dpi with the uncompressed build. PDF internals can vary across platforms.

| File | Contents |
| --- | --- |
| `main.tex` | Text, equations, figure captions, bookmarks and clickable frame areas |
| `figures.py`, `figures/` | ReportLab drawing code and vector figures |
| `study.json`, `appendix.json`, `complements.json` | Experimental data, stage counts and supplementary measurements |
| `camera.json`, `calibration.json` | Frame stack and button test |
| `claims.csv` | 91 evidence records with paths relative to the controller repository |
| `links.csv` | 108 distinct external destinations checked on December 29, 2026 |
| `verify.py`, `compact.py` | Offline data, link and rendering checks |
| `shots/` | 30 lossless emulator captures. Numeric names identify the decision just completed |
| `assets/`, `fonts/` | 14 illustration and icon assets, Nunito fonts and license |

The supplementary data retain the original experiment's field names. To regenerate them from the [study checkout](https://github.com/speccy88/gradius-iii-ppo/tree/ba8ac39731d03a88852d549a6e2539bde671c713), pass its root as the argument.

```sh
.venv/bin/python extract.py /path/to/gradius-iii-ppo
.venv/bin/python verify.py report.pdf
```

## Checking the switch on page 22

In `shots/13570.png` and `shots/13571.png`, the tile at (32, 128) spans 8 × 8 pixels. The verifier reconstructs RGB565 components and sums 2R + G + 2B over the tile. The two sums are 522 and 9,019. The prior maximum of 2,574 and the new value of 9,019 give a midpoint of 5,796.5. The test compares twice the sum with 11,593 using integers.

Pages 40 and 44 describe separate procedures for replaying the game. The source archive excludes the ROM, emulator binaries, save states, model weights and audio. Rights to game images remain with their respective owners.
