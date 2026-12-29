# Learning to play Gradius III with PPO

**Frédérick Blais · December 2026**  
Independent illustrated technical report, English edition.

[Annotated run](https://speccy88.github.io/gradius-iii-ppo/) · [Download the PDF](https://speccy88.github.io/gradius-iii-ppo/Gradius-III-PPO.pdf) · [Research archive](https://github.com/speccy88/gradius-iii-ppo/tree/main/research) · [Models](https://huggingface.co/charlie88agent/gradius-iii-ppo)

## Edit the paper

`main.tex` is the complete manuscript. Open this directory as the project root. The 44 PDF figures in `figures/` are ready to include, so compiling the paper requires only Tectonic. The reference build used Tectonic 0.17.0. A first run may fetch its standard TeX bundle. The links over the game frames use XeTeX PDF annotations.

```sh
tectonic --keep-logs --keep-intermediates main.tex
```

The output is `main.pdf` with 45 pages. To regenerate the diagrams or make the compact release copy, use Python 3.12 and install the optional requirements.

```sh
python3 -m pip install -r requirements.txt
python3 figures.py
tectonic --keep-logs --keep-intermediates main.tex
python3 compact.py
```

`compact.py` saves `report.pdf` and checks that every rendered page, text and link count match the original. It removes duplicated PDF resources without reducing image resolution. The two PDF files are build outputs and are omitted from the source archive.

## Check a measurement

- `claims.csv` lists each source, the reported unit, comparison and limits. Paths are relative to the [public research repository](https://github.com/speccy88/gradius-iii-ppo). The October report is a historical source. Its unpublished weights are unavailable.
- `study.json`, `appendix.json`, `calibration.json` and `camera.json` contain the measurements used in the figures. The public [reproduction guide](https://github.com/speccy88/gradius-iii-ppo/blob/main/research/REPRODUCTION.md) explains how to recompute them.
- `shots/` contains selected lossless frames from the local emulator. Numeric names count completed visual decisions from one. The prefix `after-` counts additional neutral frames after the final neural command. The three button images come from a separate test.
- `assets/` holds original generated illustrations and the icon sheet. Neither was input to the agent. `fonts/` contains Nunito and its SIL Open Font License.
- `language` selects the English labels for the figure generator. Machine-readable field names are shared across editions.

Game imagery belongs to its respective rights holders. This archive contains no game dump, console state, soundtrack, trained weights or compiled emulator.
