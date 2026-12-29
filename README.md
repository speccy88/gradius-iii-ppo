[![A small fighter evades two fire dragons, an original interpretation of stage five](https://huggingface.co/charlie88agent/gradius-iii-ppo/resolve/main/fire-dragons.jpg)](https://huggingface.co/charlie88agent/gradius-iii-ppo/resolve/main/highlights.mp4)

# Gradius III · Learning to fly with PPO

**Frédérick Blais** · Independent experimental report · SNES

[**Read the revised English paper**](https://speccy88.github.io/gradius-iii-ppo/Gradius-III-PPO.pdf) · [Download the LaTeX project](https://github.com/speccy88/gradius-iii-ppo/releases/download/v1.2.0/Gradius-III-PPO-source-EN.zip) · [Edit the figures](paper/BUILD.md)

The controller cleared all ten stages of the first loop from power-on, scoring **391,400 points without losing a life**. It earned six extra lives and reached the next loop with eight in reserve. Two frontends checked the same Snes9x core, including the raw frames and button stream.

[Explore the full annotated replay](https://speccy88.github.io/gradius-iii-ppo/) · [Watch the 71-second film](https://huggingface.co/charlie88agent/gradius-iii-ppo/resolve/main/highlights.mp4) · [Download the models](https://huggingface.co/charlie88agent/gradius-iii-ppo) · [Check the result](output/evidence/controle-reperes.json) · [Inspect the ten stages](mesures/production/reperes/niveaux.csv)

| A narrow passage in stage seven | The walkers in stage nine |
|:---:|:---:|
| ![Speed maze](https://huggingface.co/charlie88agent/gradius-iii-ppo/resolve/main/stage-07.png) | ![Fortress](https://huggingface.co/charlie88agent/gradius-iii-ppo/resolve/main/stage-09.png) |

*The two frames come from the verified run. The header is an AI-generated illustration.*

## How the controller works

The first experiment trained a convolutional policy on small grayscale pictures. Its [best historical short evaluation](supplied/gradius-rl/phase7_corrected_eval.json) scored 10,200 points before the 100-second limit. The new controller scored [16,000 at the same elapsed frame](output/evidence/fenetre-visuelle.json). The observation, training budget and start rule differ. The short comparison and a complete clear answer different questions.

1. **Observe.** A [C++ interface](bridge.cpp) runs Snes9x one frame at a time. Read-only game memory supplies 112 structured inputs about the ship, its equipment, earlier controls, targets and threats. These include object velocities. The policy is therefore a hybrid with privileged information.
2. **Choose.** A [neural actor](actor.py) combines the inputs through two 64-unit tanh layers. Four heads choose one of nine directions including neutral and three independent buttons, for 72 possible combinations. Each command lasts four frames.
3. **Learn.** [PPO](ppo.py) adjusts action probabilities using the outcomes of emulator rollouts. A separate critic estimates future reward. [Practice](campaign.py) uses restarts, rewards designed by hand and short exercises with extra survival checks. No demonstration dataset, human action target or imitation loss trains the released controllers.
4. **Pass control.** A [visual test](landmarks.py) follows one 8 × 8 tile. A change in its brightness triggers the next network. Training chooses the tile, sign and cutoff using successful passages. The [visual export](reperes.py) holds 1,050 ordered neural actors and their tests. Only one actor runs at a time. It contains neither a move list nor saved console states. The web replay displays recorded telemetry, which is never an input to the controller.
5. **Validate.** A normal evaluation starts at power-on, selects the default menus and waits for the first forward target. The rest runs continuously with no training saves, memory edits, continues or level skips. The global time limit can stop a test but cannot switch actors. Reaching the credits and opening the next loop are checked separately.

## Reproduce the run

Use macOS or Linux, Git, Make, a C++17 compiler, [uv](https://docs.astral.sh/uv/) and your own matching game dump. The release excludes the game, emulator binaries, save states and audio. A local copy of Snes9x.app is unnecessary. The script builds a [pinned libretro core](build.sh) under `vendor/`. The reference machine for the visual route is an Apple M2 running on CPU.

```sh
git clone https://github.com/speccy88/gradius-iii-ppo.git
cd gradius-iii-ppo
./setup.sh "/path/to/your/game.sfc"
.venv/bin/python download_models.py
```

The setup accepts a matching 512 KiB payload in a `.sfc`, `.smc` or ZIP. It normalizes the 512-byte copier header, verifies the exact [reference digest](game.py), stores the image in ignored `local/` and runs the tests. The downloader checks [SHA-256 digests](models.sha256) before installing files in ignored `output/models/`.

```sh
# Verify the existing evidence. This command does not start a new game.
.venv/bin/python verify_reperes.py --complete --audit output/evidence/audit-reperes.json --chapters output/evidence/chapitres-reperes.json

# Recompute a headless playthrough, then compare all decisions and visual handoffs.
.venv/bin/python reperes.py play --out tmp/replay.json
.venv/bin/python explain_run.py --out tmp/trace.json
cmp docs/media/trace.json tmp/trace.json

# Watch the regenerated game in ffplay, including menus and credits.
.venv/bin/python reperes.py play --full --show
```

Install FFmpeg including ffplay and ffprobe for viewing and recording. The deck of actors is ordered. A small numerical or timing change may derail a long run. Use [the reproduction guide](research/REPRODUCTION.md) to learn a fresh route, recreate the movies and run the stress study.

## What the controller can repeat

| Frozen policy | Stages | Score | Losses | Decisions |
|---|---:|---:|---:|---:|
| [Timed switches](output/evidence/campagne.json) | 10 | 364,600 | 0 | 42,096 |
| [Timed branch](output/evidence/variante-athena.json) | 10 | 362,900 | 0 | 42,211 |
| [Visual switches](output/evidence/reperes.json) | 10 | 391,400 | 0 | 37,916 |

Each row is one route from a fixed start. The second timed policy shares its first 24,321 decisions with the first. The visual model was trained on the Apple M2 CPU, with 2.36 million exploratory decisions across seven sessions, excluding earlier pretraining. The [original benchmark data](mesures/series/essais.csv) include 12 matched runs on the Apple M2 and a second machine with an RTX 2060 SUPER, plus four supplementary runs.

In [46 additional evaluations](mesures/robustness/stress.csv) both controllers cleared their standard start. Six of 22 changes still cleared with visual cues, zero with timed handoffs. **All six successes preserved the effective button stream.** Four small opening delays simply shortened the wait for the first enemy. In two other tests, the extended button hold substituted exactly the command that would have been chosen. [Check that calculation](research/check_robustness.py). The results do not demonstrate reliable recovery after deviations, human-like vision, hard-mode play or a win rate on unseen starts.

## Research files

- [The 45-page paper](docs/Gradius-III-PPO.pdf) goes from the first grayscale observations to the ten-stage run. Each stage has its own page with two game frames. Select either frame to jump into the annotated replay.
- [Inspect one flash](https://speccy88.github.io/gradius-iii-ppo/?step=13571) and use the [short Python example](research/first_handoff.py) to see the first handoff from inside the emulator.
- [Apple Silicon and NVIDIA measurements](research/HARDWARE.md) distinguish end-to-end training speed from the time required to update a network on identical data. [The evidence table](research/claims.csv) lists the source and scope of each reported comparison.
- [Rebuild the study tables and capture the frames](research/REPRODUCTION.md#recompute-the-tables-and-capture-the-examples) to inspect [the work behind each stage](research/stages.csv) and [the matched hardware runs](research/hardware.csv).
- [Recorded evidence](output/evidence/) and the [visual training log](mesures/production/reperes/campagne-journal.jsonl) support the reported result. Some filenames retain the original French names for compatibility.
- [The historical CNN](supplied/gradius-rl/train_ppo.py) and [its environment](supplied/gradius-rl/gradius_gym.py) document the early method. The historical phase-seven weights were absent from the archive. The new player started a separate training lineage.
- [The model card](https://huggingface.co/charlie88agent/gradius-iii-ppo) explains how to choose among the nine NumPy exports and six PyTorch checkpoints.

Independent research project. Gradius III, its artwork and game footage remain the property of their respective rights holders. This project is unaffiliated with the game's publisher. Snes9x is fetched from its own repository under its own terms. The generated illustrations have no role in training.
