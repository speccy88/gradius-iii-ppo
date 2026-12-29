"""Cross-check portable model, recorded evidence and PPO logs, with optional independent replay."""

import argparse
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from chapters import chapter_data, inspect_file, stage_entries
from evaluate import policy
from game import HASH
from provenance import digest, network_id, lines

OUTPUT = Path("output")
BASE = OUTPUT / "evidence"
AGREE = (
    "steps",
    "score",
    "deaths",
    "over",
    "loop_byte",
    "mode",
    "stage_index",
    "spare",
    "actions_sha256",
    "ram_sha256",
)
PIXELS = ("death_frames", "rgb565_sha256", "rgb565_frames")
ORDER = [0, 1, 2, 3, 5, 6, 4, 7, 8, 9]


def read(name):
    return json.loads((BASE / f"{name}.json").read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_training(model, meta, log, *, visual=False):
    require(digest(model) == meta["model_sha256"], "Model and provenance hashes differ")
    require(HASH == meta["rom_sha256"], "Unexpected ROM identity")
    with ZipFile(model) as package:
        expected = {"gates.npy" if visual else "lengths.npy"} | {
            f"w{i}.npy" for i in range(6)
        }
        require(
            len(package.namelist()) == 7 and set(package.namelist()) == expected,
            "Unexpected policy archive contents",
        )
    if visual:
        from reperes import read_model

        streams = read_model(model)
    else:
        streams, _ = policy(model)
    require(
        len(streams) == len(meta["networks"]) == meta["segments"],
        "Unexpected network count",
    )
    training = {r["trial"]: r for r in log if r["event"] == "update" and r["j"] == 1}
    accepted = {r["attempt"]: r for r in log if r["event"] == "accepted"}
    elapsed = 0
    last = -1
    for i, ((weights, duration), record) in enumerate(
        zip(streams, meta["networks"], strict=True)
    ):
        trial = record["trial"]
        train = training[trial]
        chosen = accepted[trial]
        if visual:
            require(
                list(duration) == chosen["gate"] == record["gate"], "Wrong learned exit"
            )
            require(
                chosen["contrast"] == record["contrast"] > 0, "No visual separation"
            )
            duration = chosen["length"]
        require(
            trial > last and record["index"] == chosen["index"] == train["i"] == i,
            "Out-of-order network",
        )
        require(
            train["gradient_steps"] == record["first_update_gradients"] > 0,
            "Missing PPO step",
        )
        require(
            record["selected_update"] == chosen["update"] >= 1, "No trained candidate"
        )
        require(
            chosen["samples"] == record["cumulative_samples"]
            and chosen["samples"] >= train["samples"],
            "Broken sample counter",
        )
        require(
            record["start"] == elapsed
            and duration == record["length"]
            and 0 < duration <= chosen["length"],
            "Invalid duration",
        )
        require(elapsed + chosen["length"] == chosen["steps"], "Desynchronized policy")
        require(
            network_id(weights) == record["weights_sha256"], f"Modified network {i}"
        )
        elapsed += duration
        last = trial
    require(
        elapsed == meta["decisions"]
        and meta["ppo_samples"] == accepted[last]["samples"],
        "Incorrect learning totals",
    )
    return elapsed


def check_play(result, first, second, audit, chapters, restart=0):
    require(first == second, "Different CPU runs")
    for key in AGREE:
        require(
            first[key] == result[key] and (audit is None or result[key] == audit[key]),
            f"Independent runs differ at {key}",
        )
    require(
        (audit is None or not audit["death_frames"])
        and not result["deaths"]
        and not result["over"],
        "A life was lost",
    )
    require(
        result["seed"] is None and result["delay"] == result["pause"] == 0,
        "Nonstandard start",
    )
    require(
        result["loop_byte"] == 1 + int(bool(restart))
        and result["mode"] == 15
        and result["stage_index"] == 0,
        "Ending transition missing",
    )
    for start in [0, restart] if restart else [0]:
        stages = stage_entries(result, start)
        require(
            [i["stage_index"] for i in stages] == ORDER,
            "A stage was skipped or reordered",
        )
    if not chapters:
        return
    require(
        all(audit[k] == result[k] for k in PIXELS),
        "Video and independent framebuffer audit differ",
    )
    require(
        result["menu_frames"] == 4000
        and result["rgb565_frames"]
        == 4000 + 4 * (result["steps"] + result["extra_passive_decisions"]),
        "Inconsistent number of frames",
    )
    require(
        chapters["source_actions"] == result["actions_sha256"], "Wrong chapter source"
    )
    require(len(chapters["entries"]) == (23 if restart else 12), "Missing chapters")
    ending = next(
        r["step"] for r in result["events"] if r["loop_byte"] == result["loop_byte"]
    )
    expected, _ = chapter_data(result, ending, restart)
    require(chapters["entries"] == expected, "Chapter mismatch")


def validate_source(model, meta, directory=""):
    return check_training(
        model,
        meta,
        lines(Path("mesures/production") / directory / "campagne-journal.jsonl"),
    )


def check_combined(model):
    manifest = json.loads(model.read_text())
    meta = read("provenance-deux-tours")
    require(
        digest(model) == meta["model_sha256"] and meta["rom_sha256"] == HASH,
        "Bad combined model identity",
    )
    base = read("campagne")
    gap = manifest["credits"]
    require(
        gap == meta["credits"]
        and gap["duration"] == base["extra_passive_decisions"]
        and gap["expected_score"] == base["score"]
        and gap["before"] == base["ram_sha256"]
        and meta["actions_sha256"] == base["actions_sha256"],
        "Bad intermission",
    )
    active = count = 0
    for part, source, folder in [
        ("first", "provenance", ""),
        ("second", "provenance-tour2", "difficile"),
    ]:
        src = read(source)
        info = manifest[part]
        require(
            meta[part] == info
            and info["sha256"] == src["model_sha256"]
            and info["decisions"] == src["decisions"],
            "Combined provenance mismatch",
        )
        active += validate_source(model.with_name(info["name"]), src, folder)
        count += src["segments"]
    require(
        meta["active_decisions"] == active
        and meta["decisions"] == active + gap["duration"],
        "Bad total",
    )
    return meta["decisions"], count, manifest["first"]["decisions"] + gap["duration"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--video",
        type=Path,
        help="Optional full movie to verify, including its encoded stream",
    )
    ap.add_argument(
        "--replay",
        action="store_true",
        help="Play using the supplied Python frontend, from power-on through the credits",
    )
    variant = ap.add_mutually_exclusive_group()
    variant.add_argument(
        "--alternative",
        action="store_true",
        help="Check the branch completed on Athena",
    )
    variant.add_argument(
        "--double", action="store_true", help="Check both tours together"
    )
    options = ap.parse_args()
    restart = 0
    if options.double:
        model = OUTPUT / "models/deux-tours.json"
        elapsed, networks, restart = check_combined(model)
        reference, label = "deux-tours", "deux-tours"
        chapters = read("chapitres-deux-tours")
        run_a, run_b = read("mac-deux-tours"), read("athena-deux-tours")
    elif options.alternative:
        if options.video:
            ap.error("Select a filmed campaign to verify the movie")
        model = OUTPUT / "models/variante.npz"
        meta = read("provenance-variante")
        elapsed, networks = (
            validate_source(model, meta, "alternative"),
            meta["segments"],
        )
        reference, label = "variante-athena", "variante"
        chapters = None
        run_a, run_b = read("variante-athena"), read("variante-athena-avant")
    else:
        model = OUTPUT / "models/campagne.npz"
        meta = read("provenance")
        elapsed, networks = validate_source(model, meta), meta["segments"]
        reference = label = "campagne"
        chapters = read("chapitres")
        run_a, run_b = read("mac-campagne"), read("athena-campagne")
    result = read(reference)
    audit = None if options.alternative else read("audit-" + label)
    require(
        elapsed == result["steps"]
        and (audit is None or networks == audit["policies_used"]),
        "Incompatible export and evaluation",
    )
    if restart:
        require(
            audit["between_loops_passive_decisions"]
            == read("campagne")["extra_passive_decisions"],
            "Bad intermission count",
        )
    check_play(result, run_a, run_b, audit, chapters, restart)
    if options.video:
        movie = inspect_file(options.video, result["rgb565_frames"], True)
        for key in ("file_sha256", "stream_hash"):
            require(movie[key] == chapters["video"][key], f"Different {key}")
    if options.replay:
        with TemporaryDirectory() as directory:
            replay = Path(directory) / "replay.json"
            subprocess.run(
                [
                    sys.executable,
                    "audit_run.py",
                    str(model),
                    "--effects",
                    "--compare",
                    str(BASE / f"{reference}.json"),
                    "--out",
                    str(replay),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            current = json.loads(replay.read_text())
            previous = audit if audit is not None else result
            keys = [*AGREE]
            if audit:
                keys.extend([*PIXELS, "same_state_probes", "milestones"])
            for key in keys:
                require(current[key] == previous[key], f"Replay differs at {key}")
    print(
        json.dumps(
            dict(
                verified=True,
                platforms=["athena"] if options.alternative else ["mac", "athena"],
                stages=len(ORDER) * (2 if restart else 1),
                networks=networks,
                score=result["score"],
                decisions=elapsed,
                deaths=result["deaths"],
                frames=result.get("rgb565_frames", 4000 + 4 * elapsed),
                replayed=options.replay,
                movie_verified=bool(options.video),
            )
        )
    )


if __name__ == "__main__":
    main()
