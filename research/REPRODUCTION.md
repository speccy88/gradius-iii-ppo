# Reproduction guide

Run these commands from the repository root after [setup](../README.md#reproduce-the-run). Keep new runs and regenerated media in ignored directories. The raw game, intermediate emulator states, compiled core and virtual environments remain private.

## What can be reproduced?

The [weights](https://huggingface.co/charlie88agent/gradius-iii-ppo) and a matching cartridge dump let you play a frozen policy from boot. The public journal lets you trace which update produced each accepted actor without storing the training saves. Training again is a separate experiment. Numerical precision, the sequence of restarts and the choice to reopen an earlier section can change the result.

The setup uses Python 3.12 and the local platform. The final visual campaign ran on the CPU of an Apple M2. The paired hardware series used a separate PyTorch 2.7.1 environment on both hosts. The learning experiments described here default to CPU. The legacy scripts in `supplied/gradius-rl/` additionally need Gymnasium. Their core and ROM paths have been made portable. Historical CNN weights were unavailable.

## Verify both interfaces

```sh
mkdir -p tmp
.venv/bin/python download_models.py --all
.venv/bin/python verify_result.py
.venv/bin/python verify_result.py --alternative
.venv/bin/python verify_reperes.py --complete --audit output/evidence/audit-reperes.json --chapters output/evidence/chapitres-reperes.json
.venv/bin/python reperes.py play --full --out tmp/full.json
.venv/bin/python audit_reperes.py output/models/reperes.npz --out tmp/independent.json --compare tmp/full.json
.venv/bin/python explain_run.py --out tmp/trace.json --details tmp
cmp tmp/trace.json docs/media/trace.json
```

`verify_reperes.py` checks stored evidence. `reperes.py` uses the C++ frontend. `audit_reperes.py` runs the same core through the earlier Python frontend, with its own tile arithmetic. Both paths share the neural inference and object features. The comparison covers commands, final work RAM, ordered stages and the raw framebuffer sequence. Use `--movie output/Gradius-III-reperes.mp4` with the verifier to check the full release film byte for byte. The smaller web encode has a different digest.

The original menus are scripted. The ship comes under neural control when a forward target is present. One new controller decision drives four SNES frames. The read-only interface does not expose an action for writing to RAM. Every learning restart is local to practice. No in-game checkpoint is loaded during a recorded test.

## Train an actor or a visual chain

For a fresh general policy or a new visual run, choose an unused path. Train the general policy first if you want to study acquisition from random initialization. The second example starts from a released PPO actor, as the recorded visual experiment did.

```sh
.venv/bin/python train.py --run runs/my-general --workers 6 --seed 389 --steps 5000000 --device cpu
.venv/bin/python benchmark.py output/models/reactif-4032000.npz --out tmp/reference.json
.venv/bin/python ablation.py output/models/reactif-4032000.npz --count 25 --out tmp/ablation.json

.venv/bin/python campaign.py --run runs/my-visual --seed 7129 --workers 4 --per-worker 2 --span 45 --guard 28 --minimum 3 --maximum 16 --warm output/models/depart-front-230400.pt --target 47000 --visual --adaptive --focus --precision --main-route --patience 65
```

The target is the number of decisions covered by a playable policy, not the number of actions sampled while learning. A clean stop can be requested by creating `stop` inside the active run directory. Move that file aside before resuming. Preserve a copy of the run before using `--rewind`, which replaces its tail.

- `span` is the desired length of one accepted exercise. `guard` extends the survival test past the intended exit.
- `precision` emphasizes survival. `adaptive` permits shorter attempts after failure and reuse of earlier policy weights.
- `terrain` adds a pixel-clearance term to the reward in specific scenes. The actor still has 112 structured inputs.
- `main-route` treats a specific optional detour as a failed practice attempt. It does not patch the game.
- The [seven recorded sessions](../mesures/production/reperes/campagne-sessions.csv) changed the horizon, initialization and terrain signal. The complete settings, including intervention points, are in [recorded_sessions](../output/evidence/provenance-reperes.json). Changing them automatically at a fixed time could alter the resulting trajectory.

Run `.venv/bin/python reperes.py export --help` for the export interface. The active model is made of six neural arrays and one gate array. Load the NumPy exports with `allow_pickle=False`. Verify the checksums before loading the separate PyTorch checkpoints and use `weights_only=True`.

## Test the fixed policies

```sh
.venv/bin/python stress.py --workers 3 --out tmp/stress
.venv/bin/python research/check_robustness.py
```

The first command generates new runs. The second checks the published [trial data](../mesures/robustness/) and the [recorded command stream](../docs/media/trace.json). Both timed and visual policies use the same schedule. Menu delays are 1, 16 and 60 frames. Opening delays are 1, 4, 8 and 16. The previous action is held for one or four more frames before decisions 750, 5000, 15000, 25000 and 35000. Five sampling seeds complete the schedule. Decision numbers do not guarantee equivalent scenes across policies. The stress loop checks deaths at step boundaries. The main victory audit additionally checks each frame.

## Produce a silent film

Install FFmpeg with libx264, ffprobe and `rsvg-convert`. The chapter command below uses the ending of this particular run. For a newly trained route determine the ending from its own event log.

```sh
.venv/bin/python reperes.py play --full --movie tmp/visual.mp4 --out tmp/visual.json
.venv/bin/python audit_reperes.py output/models/reperes.npz --out tmp/audit.json --compare tmp/visual.json
.venv/bin/python chapters.py tmp/visual.mp4 tmp/visual.json tmp/chapters.mp4 --index tmp/chapters.json --ending 37892 --publish-run tmp/film.json
.venv/bin/python resume_visuel.py --movie tmp/chapters.mp4 --recording tmp/film.json --audit tmp/audit.json --out tmp/highlights.mp4 --index tmp/highlights.json
.venv/bin/python web_video.py --movie tmp/chapters.mp4 --index tmp/highlights.json --dest tmp/web
```

The browser reads the compact trace only to annotate the decoded video. Each `data` row contains the button mask, ship X, ship Y, score and raw brightness after four frames. Each `exits` row holds the final decision number, tile, direction and twice the cutoff. Chapter offsets are in milliseconds. The first 4,341 frames include the wait for a target. Using the compressed video to recompute brightness would introduce avoidable error.

## Recompute the tables and capture the examples

```sh
.venv/bin/python research/derive.py
.venv/bin/python research/calibration.py tmp/pad
.venv/bin/python explain_run.py --out tmp/trace.json --details tmp/neurons --shots tmp/plates
cmp docs/media/trace.json tmp/trace.json
cmp research/neural-examples.json tmp/neurons/neural-examples.json
cmp research/calibration.json tmp/pad/calibration.json
```

The first command uses only Python 3.12 and the included logs. It rebuilds [the study data](study.json), [hardware table](hardware.csv) and [stage counts](stages.csv). The other two commands need the local game and compiled core. The button fixture compares Y and A from one identical saved state, without training a policy. The final command reevaluates the frozen visual networks and verifies every tile measurement, the complete action sequence, the order of handoffs and final memory. It exports the uncompressed RGB examples as lossless PNG files. Names count **completed decisions from one**, after the menus and the wait for first contact.

An attempt belongs to the stage at its starting point. A retry is logged when no candidate qualifies, and a backtrack removes one or more previously accepted segments. A handoff belongs to the stage containing its last decision on the successful route. A segment can cross a stage boundary. Practice samples count exploratory steps in the visual training journal, excluding the earlier general actor, evaluation checks and movie rendering.

### See the original inputs

For the historical four-frame stack, install Gymnasium with `uv pip install gymnasium==1.4.0`. Run `.venv/bin/python research/camera.py tmp/camera.json` and compare the result with [camera.json](camera.json). This invokes the supplied environment on the same 1,136-frame calibration sequence. The four grayscale matrices are the actual observation in this diagnostic. No historical network weights are used.

With `--shots` the trace exporter also continues with neutral inputs for the closing sequence. The `after-` filenames use elapsed console frames from the end of neural control. The ending is checked against the first-loop release.

### Reproduce the worked examples in the paper

```sh
python3 research/appendix.py
.venv/bin/python research/first_handoff.py
```

The first command rebuilds [the appendix data](appendix.json) from the published logs, including the fixed-input timings and the origin of every retained actor. It needs no emulator. The second runs the [minimal player](first_handoff.py) on your local game, printing the initial decision, the first change of network and the next command. The example stops on the visual cue. Its upper bound only guards against an unexpected start.

For a later example, [open the flash in the film](https://speccy88.github.io/gradius-iii-ppo/?step=13571). [Figure sources and build instructions](../paper/BUILD.md) accompany the [English paper](../docs/Gradius-III-PPO.pdf). The [evidence table](claims.csv) maps specific conclusions to data and limitations.
