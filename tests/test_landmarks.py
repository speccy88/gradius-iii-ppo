"""The visual player switches by measured contrast, including on a dark screen."""

import numpy as np
import pytest

from audit_reperes import seen
from landmarks import Contrast, features, crossed, fit
from reperes import read_model, SHAPES


def test_visual_exit_detects_both_signs_on_first_new_screen():
    dark = np.zeros((224, 256), dtype=np.uint16)
    light = dark.copy()
    light[24:32, 240:248] = 0xFFFF
    for start, end in [(dark, light), (light, dark)]:
        model = Contrast()
        for _ in range(8):
            assert model.add(features(start)) is None
        gate, gap = model.add(features(end))
        assert gap == 187 * 64
        assert gate[0] == 32 * 3 + 30
        for image in (start, end):
            assert (
                bool(crossed(image, gate)) == bool(seen(image, gate)) == (image is end)
            )
        assert model.add(features(start)) is None


def test_visual_exit_rejects_nonseparating_candidates():
    model = Contrast()
    assert model.add(np.array([8, 1], np.int32)) is None
    assert model.add(np.array([4, 6], np.int32)) == ((1, 1, 7), 5)
    assert model.add(np.array([5, 2], np.int32)) is None
    assert model.add(np.array([3, 6], np.int32)) == ((0, -1, 7), 1)


def test_visual_model_has_no_schedule_and_no_time_features(tmp_path):
    path = tmp_path / "reperes.npz"
    w = {f"w{i}": np.ones((2, *shape), np.float32) for i, shape in enumerate(SHAPES)}
    gates = np.array([[80, 1, 54], [320, -1, 179]], np.int32)
    np.savez(path, **w, gates=gates)
    agents = read_model(path)
    assert len(agents) == 2 and agents[1][1] == (320, -1, 179)
    assert np.all(agents[0][0][0][:112] == 1)
    assert not np.any(agents[0][0][0][112:])
    np.savez(path, **w, gates=gates, lengths=[1, 2])
    with pytest.raises(ValueError):
        read_model(path)
    gates[0, 0] = 900
    np.savez(path, **w, gates=gates)
    with pytest.raises(ValueError):
        read_model(path)


def test_late_clock_inputs_not_accepted_by_fitter():
    weights = [np.ones((128, 64), np.float32)]
    with pytest.raises(ValueError, match="Time"):
        fit(None, None, 0, weights, 12, 20)


def test_delays_and_midgame_holds_have_separate_scenarios():
    from collections import Counter
    from stress import schedule

    cases = schedule()
    assert Counter(name for name, _ in cases) == dict(
        standard=1, menu=3, opening=4, hold=10, sample=5
    )
    assert len(set(tuple(sorted(params.items())) for _, params in cases)) == len(cases)


def test_cue_and_credits_need_not_align_with_four_frame_control():
    from chapters import chapter_data, time_ms

    run = dict(
        steps=500,
        menu_frames=4341,
        extra_passive_frames=409,
        events=[dict(stage_index=0, loop_byte=1, step=489)],
    )
    index, text = chapter_data(run, 489)
    assert index[0]["ms"] == 0
    assert index[1]["ms"] == time_ms(0, 4341)
    assert index[-1]["ms"] == time_ms(489, 4341)
    assert f"END={time_ms(0,4341+500*4+409)}" in text


def test_live_video_seek_is_bound_to_the_selected_player(tmp_path):
    import json
    import hashlib
    from reperes import presentation_start

    path = tmp_path / "models" / "reperes.npz"
    evidence = tmp_path / "evidence"
    path.parent.mkdir()
    evidence.mkdir()
    path.write_bytes(b"serialized visual networks")
    (evidence / "reperes.json").write_text(
        json.dumps(
            dict(
                model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                actions_sha256="recorded",
            )
        )
    )
    (evidence / "chapitres-reperes.json").write_text(
        json.dumps(
            dict(
                source_actions="recorded",
                entries=[
                    dict(step=234, title="Niveau 2"),
                    dict(step=900, title="Fin de partie et générique"),
                ],
            )
        )
    )
    assert presentation_start(path, 2, False) == 234
    assert presentation_start(path, None, True) == 450
    path.write_bytes(b"different player")
    with pytest.raises(ValueError, match="does not match"):
        presentation_start(path, 2, False)


def test_visual_level_counts_split_at_switches_without_double_counting():
    from mesures_reperes import levels
    from verify_result import ORDER

    events = [
        dict(step=5 * i, stage_index=stage, score=100 * i, spare=2, loop_byte=0)
        for i, stage in enumerate(ORDER)
    ]
    sample = dict(
        model_sha256="policy",
        actions_sha256="run",
        game_cleared=True,
        deaths=0,
        events=events,
        step=50,
        steps=50,
        score=1000,
        spare=2,
        menu_frames=4341,
        gate_steps=list(range(5, 51, 5)),
        networks=10,
    )
    audit = sample | dict(
        exits=[
            dict(sign=1, boundary=45, previous_extreme=30, tile=548) for _ in range(10)
        ]
    )
    table = levels(sample, audit)
    assert [row["stage_index"] for row in table] == ORDER
    assert all(
        row["decisions"] == 5
        and row["visual_exits"] == 1
        and row["score_gain"] == 100
        and row["min_gap"] == 15
        for row in table
    )
    with pytest.raises(ValueError, match="Audit mismatch"):
        levels(sample, audit | dict(actions_sha256="other"))
