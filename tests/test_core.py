"""Empirical RAM calibration for the supplied ROM. Never used for learning."""

import pytest
import numpy as np
from game import Game, B, Y, A, UP, LEFT, ship, score, observe, died


@pytest.fixture(scope="module")
def core():
    g = Game()
    yield g, g.save()
    g.close()


def test_boot_and_death(core):
    g, state = core
    g.load(state)
    assert ship(g.r) == (128, 128) and score(g.r) == 0 and g.r[0x7C] == 2
    assert not g.mem.flags.writeable
    g.run(B | Y, 490, 0)
    assert not died(g.r)
    g.run(B | Y, 1, 0)
    assert died(g.r)
    assert g.r[0x20A] != 0
    g.run(B | Y, 183, 0)
    assert not g.r[0x20A] and g.r[0x7C] == 1
    g.run(B | Y, 3254 - 674, 0)
    assert g.r[0x72] == 2 and g.r[0x7C] == 255


def test_render_and_state(core):
    g, state = core
    results = []
    for render in (0, 1, 2):
        g.load(state)
        g.run(UP | LEFT | B | Y, 40, render)
        g.run(LEFT | B | Y, 60, render)
        g.run(B | Y, 500, render)
        results.append(g.mem.copy())
        assert ship(g.r) == (39, 99) and score(g.r) == 500
        assert observe(g)[24] == 1
        if render:
            assert g.rgb().shape == (224, 256, 3)
    assert np.array_equal(results[0], results[1]) and np.array_equal(
        results[1], results[2]
    )


def test_activation_is_a(core):
    g, state = core
    g.load(state)
    g.run(UP | LEFT | B | Y, 40, 0)
    g.run(LEFT | B | Y, 60, 0)
    g.run(B | Y, 1036, 0)
    assert g.r[0xB0] == 2
    ready = g.save()
    g.run(Y, 8, 0)
    assert g.r[0xB0] == 2 and not g.r[0xB4]
    g.load(ready)
    g.run(A, 8, 0)
    assert not g.r[0xB0] and g.r[0xB4] == 11


def test_last_step_explosion_rejected_even_with_survival_reward(core):
    from campaign import rollout_skill

    g, state = core
    w = [
        np.zeros(s, np.float32)
        for s in [(128, 64), (64,), (64, 64), (64,), (64, 15), (15,)]
    ]
    # Force the same stationary test controls as the death calibration.
    w[-1][[0, 10, 12, 13]] = 50
    short, ok = rollout_skill(g, state, 0, w, 122, seed=11, survival=True)
    full, still_alive = rollout_skill(g, state, 0, w, 123, seed=11, survival=True)
    assert len(short[1]) == 122 and ok
    assert len(full[1]) == 123 and not still_alive
    # The calibrated first explosion starts on frame 491. Shift the exercise
    # by three frames to put this event exactly at its final frame.
    g.load(state)
    g.run(B | Y, 3, 0)
    last, alive_at_end = rollout_skill(g, g.save(), 0, w, 122, seed=11, survival=True)
    assert len(last[1]) == 122 and not alive_at_end
    check = rollout_skill(g, state, 0, w, 123, cut=110, survival=True)
    assert check["dead"] and not check["summary"]["dead"]


def test_secret_zone_is_not_a_continue_screen():
    from game import game_over

    r = bytearray(0x100)
    r[0x70], r[0x72], r[0x7C] = 16, 2, 6
    assert not game_over(r)
    r[0x70], r[0x7C] = 10, 255
    assert game_over(r)


def test_equal_weighted_distance_keeps_first_target(core):
    """Synthetic observations, without modifying emulator RAM."""
    from types import SimpleNamespace

    g, _ = core
    data = np.zeros(131072, np.uint8)
    ship_x, ship_y = 16, 54
    data[0x20A], data[0x20E] = ship_x, ship_y
    for base, dx, dy in [(0x8C0, 79, 6), (0x900, 27, 86)]:
        data[base + 1] = 128
        data[base + 16] = 12
        data[base + 10], data[base + 14] = ship_x + dx, ship_y + dy
    # 79 + .65*6 and 27 + .65*86 both round once to 82.9.
    simulated = SimpleNamespace(mem=data, bridge=g.bridge)
    obs = observe(simulated)
    np.testing.assert_allclose(obs[33:35], [79 / 112, 6 / 96])


def test_visible_start_and_switch_can_be_reproduced_without_time(core):
    from landmarks import crossed, first_contact, fit, screen, reactive

    g, state = core
    g.load(state)
    waited = first_contact(g)
    assert observe(g)[32] == 1 and 0 <= waited < 480
    trigger = g.mem.copy()
    g.load(state)
    delay = min(8, waited)
    if delay:
        g.run(0, delay, 0)
    assert first_contact(g) + delay == waited
    np.testing.assert_array_equal(trigger, g.mem)
    initial = g.save()
    fixed = [
        np.zeros(s, np.float32)
        for s in [(128, 64), (64,), (64, 64), (64,), (64, 15), (15,)]
    ]
    fixed[-1][[5, 10]] = 1
    result = fit(g, initial, 0, fixed, 10, 18)
    assert result and result["gap"] > 0
    for render in (1, 2):
        g.load(initial)
        pad = 0
        for i in range(1, result["length"] + 1):
            pad = reactive(fixed, g, pad)
            g.run(pad, 4, render)
            assert bool(crossed(screen(g), result["gate"])) == (i == result["length"])
