"""Verify a visual checkpoint and its recorded Snes9x playback, without a new game."""

from argparse import ArgumentParser
import json
from pathlib import Path

from chapters import chapter_data, inspect_file
from provenance import digest, lines
from verify_result import ORDER, require, check_training


def verify(
    model, proof, result, journal, movie=None, audit=None, chapters=None, complete=False
):
    meta = json.loads(proof.read_text())
    game = json.loads(result.read_text())
    log = lines(journal)
    length = check_training(model, meta, log, visual=True)
    require(game["model_sha256"] == meta["model_sha256"], "Wrong active model")
    require(
        game["steps"] == length and game["frames"] == length * 4,
        "Invalid exercise length",
    )
    require(game["cue_wait"] == meta["neutral_frames"], "Opening not recognized")
    require(
        game["finished"]
        and game["transitions"] == game["networks"] == meta["segments"],
        "Missing learned transition",
    )
    require(
        game["seed"] is None
        and not any(game[k] for k in ("delay", "pause", "hold", "hold_at")),
        "Start modified",
    )
    require(
        game["gate_steps"] == [r["start"] + r["length"] for r in meta["networks"]],
        "Replay deviated from visual exits",
    )
    require(
        game["every_frame"] and not game["deaths"] and not game["over"],
        "Expected a full-rate, no-death prefix",
    )
    last = meta["networks"][-1]["trial"]
    reference = next(
        r for r in log if r["event"] == "accepted" and r["attempt"] == last
    )
    require(
        all(game[k] == v for k, v in (reference["end"] | reference["mark"]).items()),
        "Wrong final game state",
    )
    stages = []
    for event in game["events"]:
        if event["loop_byte"] == 1:
            break
        if not stages or event["stage_index"] != stages[-1]:
            stages.append(event["stage_index"])
    require(stages and stages == ORDER[: len(stages)], "Stage ordering changed")
    cleared = game["loop_byte"] == 1 and game["mode"] == 15 and stages == ORDER
    require(game["game_cleared"] == cleared, "Wrong win status")
    if complete:
        require(cleared, "An unfinished policy is not a victory")
    count = game["frames"]
    if "rgb565_frames" in game:
        require(
            game["menu_frames"] == 4000 + game["cue_wait"], "Wrong opening frame count"
        )
        require(not cleared or game["extra_passive_frames"] > 0, "Ending not recorded")
        count += game["menu_frames"] + game["extra_passive_frames"]
        require(count == game["rgb565_frames"], "Wrong full movie frame count")
        if cleared:
            window = game["reference_window"]
            require(
                window["active_frames"] + game["cue_wait"]
                == window["after_menus"]
                == 6000,
                "Incorrect report horizon",
            )
            following = game["next_tour"]
            require(
                (following["stage_index"], following["mode"], following["loop_byte"])
                == (0, 6, 1)
                and following["modes"][-1] == 6
                and 0 < following["frames_after_movie"] <= 600
                and following["spare"] == game["spare"],
                "Missing playable first stage of next tour",
            )
    if audit:
        from audit_reperes import verify as check_independent

        check_independent(
            model,
            json.loads(audit.read_text()),
            game,
            proof,
            journal,
            partial=not cleared,
        )
    if chapters:
        chapter_index = json.loads(chapters.read_text())
        require(
            chapter_index["source_actions"] == game["actions_sha256"],
            "Different controls for chapters",
        )
        require(
            chapter_index["video"]["file_sha256"] == game["movie_sha256"],
            "Wrong movie for chapter index",
        )
        first_end = next(
            (e["step"] for e in game["events"] if e["loop_byte"] == 1), None
        )
        expected, _ = chapter_data(game, first_end)
        require(chapter_index["entries"] == expected, "Invalid chapter list")
    if movie:
        require(digest(movie) == game["movie_sha256"], "Movie hash mismatch")
        info = inspect_file(movie, count)
        if chapters:
            for item, entry in zip(info["chapters"], expected, strict=True):
                require(
                    item["tags"]["title"] == entry["title"]
                    and abs(float(item["start_time"]) * 1000 - entry["ms"]) <= 1,
                    "Wrong chapter in movie",
                )
    return dict(
        verified=True,
        game_cleared=cleared,
        level_reached=len(stages),
        levels_cleared=len(stages) if cleared else len(stages) - 1,
        score=game["score"],
        deaths=game["deaths"],
        active_decisions=length,
        visual_exits=meta["segments"],
        sampled_to_last_accepted=meta["ppo_samples"],
        total_sampled=log[-1]["samples"],
        movie_verified=bool(movie),
        recorded_frames=count,
        independent_replay_verified=bool(audit),
        chapters_verified=bool(chapters),
        reference_window=game.get("reference_window"),
        next_tour=game.get("next_tour"),
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--movie", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--complete", action="store_true", help="Require a successful ten-stage run"
    )
    parser.add_argument(
        "--audit", type=Path, help="Verify the independent SnesCore playback log"
    )
    parser.add_argument("--chapters", type=Path, help="Check the recorded stage index")
    options = parser.parse_args()
    result = verify(
        Path("output/models/reperes.npz"),
        Path("output/evidence/provenance-reperes.json"),
        Path("output/evidence/reperes.json"),
        Path("mesures/production/reperes/campagne-journal.jsonl"),
        options.movie,
        options.audit,
        options.chapters,
        options.complete,
    )
    if options.out:
        options.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
