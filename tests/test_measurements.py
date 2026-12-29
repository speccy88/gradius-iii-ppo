"""Evidence tools should describe the run without steering it."""

import numpy as np
from audit_run import measure_inputs, probe_inputs
from chapters import chapter_data, time_ms
from actor import pick, predict


def test_chapters_do_not_treat_ids_as_ordinals():
    events = [
        dict(stage_index=k, step=step, score=points, loop_byte=loop, spare=3)
        for step, k, points, loop in [
            (42, 0, 200, 0),
            (2944, 1, 17100, 0),
            (6582, 2, 40000, 0),
            (12499, 3, 87500, 0),
            (16806, 5, 170300, 0),
            (17020, 5, 170400, 0),
            (20245, 6, 222100, 0),
            (24850, 4, 237900, 0),
            (26000, 0, 216400, 1),
        ]
    ]
    data = dict(events=events, steps=26000, extra_passive_decisions=350)
    chapters, meta = chapter_data(data, 25985)
    assert [r["step"] for r in chapters] == [
        0,
        2944,
        6582,
        12499,
        16806,
        20245,
        24850,
        25985,
    ]
    assert chapters[6]["stage_index"] == 4 and chapters[6]["title"] == "Niveau 7"
    assert chapters[4]["title"] == "Niveau 5" and chapters[4]["stage_index"] == 5
    assert meta.endswith("title=Fin de partie et générique\n")
    assert f"END={time_ms(26350)}" in meta
    assert time_ms(1500) == 99836
    with_boot, text = chapter_data(data | {"menu_frames": 4000}, 25985)
    assert with_boot[0]["step"] is None and with_boot[0]["ms"] == 0
    assert with_boot[1]["ms"] == time_ms(1000)
    assert f"END={time_ms(27350)}" in text


def test_probe_does_not_modify_observations():
    w = [
        np.zeros(s, np.float32)
        for s in [(128, 64), (64,), (64, 64), (64,), (64, 15), (15,)]
    ]
    # A synthetic policy with exactly one useful object feature.
    w[0][24, 0] = w[2][0, 0] = w[4][0, 3] = 1.0
    x = np.ones(128, np.float32)
    action = pick(predict(w, x))
    stats = measure_inputs()
    probe_inputs(stats, w, x, action)
    assert stats["direction_histogram"][3] == 1
    assert stats["different_choice"] == dict(no_objects=1, no_clock=0, clock_only=1)
    assert (x == 1).all() and pick(predict(w, x)) == action


def test_secret_room_does_not_change_regular_stage_numbering():
    from chapters import stage_entries

    entries = stage_entries(
        dict(
            events=[
                dict(step=i, stage_index=idx, loop_byte=0, score=0, spare=2)
                for i, idx in enumerate([0, 1, 2, 3, 5, 6, 4, 14, 4, 7], 1)
            ]
        )
    )
    assert [x["title"] for x in entries[-4:]] == [
        "Niveau 7",
        "Zone bonus",
        "Niveau 7 · retour",
        "Niveau 8",
    ]


def test_wall_reward_uses_visible_colors_and_free_space():
    from terrain import corridor_score, opening_distance

    screen = np.zeros((224, 256), np.uint16)
    # A column of blue-green stone with a visible opening.
    screen[10:137, 90:124] = (11 << 11) | (33 << 5) | 16
    screen[181:209, 90:124] = (11 << 11) | (33 << 5) | 16
    unchanged = screen.copy()
    assert opening_distance(screen, 16, 56) > 50
    assert opening_distance(screen, 16, 160) <= 2
    assert corridor_score(screen, 14, 16, 160) > corridor_score(screen, 14, 16, 56)
    assert corridor_score(screen, 0, 16, 56) == 0
    np.testing.assert_array_equal(screen, unchanged)


def test_metal_foreground_cost():
    from terrain import corridor_score

    image = np.zeros((224, 256), np.uint16)
    assert abs(corridor_score(image, 4, 48, 129)) < 0.02
    image[100:151, 54:140] = (3 << 11) | (12 << 5) | 23
    assert corridor_score(image, 4, 48, 129) < -0.25


def test_fortress_distinguishes_wall_from_blue_background():
    from terrain import corridor_score

    image = np.full((224, 256), 8, np.uint16)
    assert abs(corridor_score(image, 8, 40, 42)) < 0.02
    image[:90, 70:163] = (9 << 11) | (20 << 5) | 15
    image[139:, 70:163] = (13 << 11) | (30 << 5) | 20
    assert corridor_score(image, 8, 40, 42) < -0.23
    assert abs(corridor_score(image, 8, 40, 117)) < 0.02
