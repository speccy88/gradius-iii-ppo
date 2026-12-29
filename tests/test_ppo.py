import itertools
import math
import numpy as np
import torch
from ppo import PPO, gae, distributions
from actor import predict, pad, pick
from game import B, Y, A, UP, LEFT, RIGHT, DOWN, score


def test_actions():
    masks = {pad(a) for a in itertools.product(range(9), range(2), range(2), range(2))}
    assert len(masks) == 72
    assert all(not (p & UP and p & DOWN or p & LEFT and p & RIGHT) for p in masks)
    assert pad((2, 1, 0, 1)) == (UP | RIGHT | B | A)
    assert pad((5, 0, 1, 0)) == (DOWN | Y)


def test_score():
    ram = bytearray(0x2000)
    for n in (0, 9900, 10200, 456780, 999990):
        ram[0x1F44:0x1F47] = bytes.fromhex("%06d" % n)[::-1]
        assert score(ram) == n


def test_distribution_and_sampling():
    x = torch.zeros((2, 15))
    a = torch.tensor([[0, 0, 0, 0], [7, 1, 1, 1]])
    lp, h = distributions(x, a)
    assert torch.allclose(lp, -h)
    assert torch.allclose(h, torch.full((2,), math.log(72)))
    assert pick(x[0].numpy(), np.array([0.95, 0.6, 0.4, 0.3])) == (8, 0, 1, 1)


def test_gae_terminal_and_truncation():
    values = torch.tensor([[1.0, 1.0], [3.0, 3.0], [4.0, 4.0]])
    r = torch.tensor([[2.0, 2.0], [5.0, 5.0]])
    end = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    # First trajectory has a reset inside batch and a nonterminal final step.
    assert torch.allclose(
        gae(r, values, end, 0.5, 1.0), torch.tensor([[1.0, 3.5], [4.0, 2.0]])
    )


def test_inference_and_update(tmp_path):
    torch.manual_seed(31)
    model = PPO()
    rng = np.random.default_rng(421)
    x = rng.normal(size=(65, 128)).astype(np.float32)
    w = model.weights()
    np.testing.assert_allclose(
        predict(w, x), model.pi(torch.from_numpy(x)).detach().numpy(), atol=1e-5
    )
    actions = np.array([pick(predict(w, o), rng.random(4)) for o in x[:-1]])
    metrics = model.update(
        [(x, actions, (actions[:, 0] == 4) * 1.0, np.arange(64) == 63)]
    )
    assert metrics["gradient_steps"] > 0 and metrics["n"] == 64
    assert any(not np.array_equal(a, b) for a, b in zip(w, model.weights()))
    model.save(tmp_path / "roundtrip.pt", (64, 1, 0))
    restored = PPO()
    assert restored.load(tmp_path / "roundtrip.pt") == (64, 1, 0)
    np.testing.assert_array_equal(
        predict(model.weights(), x), predict(restored.weights(), x)
    )


def test_continuous_policy_transfer():
    from actor import TIMES
    from campaign import carry_forward

    w = PPO().weights()
    x = np.random.default_rng(55).normal(size=(50, 128)).astype(np.float32)
    x[:, -16:] = TIMES[53:103]
    y = predict(w, x)
    x[:, -16:] = TIMES[:50]
    np.testing.assert_allclose(y, predict(carry_forward(w, 53), x), atol=1e-6)


def test_retreat_counts_decisions_not_files(tmp_path):
    from campaign import retreat, anchor_path

    (tmp_path / "anchors").mkdir()
    anchor_path(tmp_path, 1).write_bytes(b"existing")
    items = [dict(length=l_) for l_ in (48, 48, 24, 12, 12)]
    progress = dict(reached=144, skills=items, retries=3)
    assert retreat(None, tmp_path, progress, 60) == (4, 96)
    assert progress == dict(reached=48, skills=[dict(length=48)], retries=0)


def test_export_contains_only_weights_and_lengths(tmp_path):
    from campaign import save_skill, skill_path, write_json
    from export_policy import export
    from evaluate import policy

    (tmp_path / "skills").mkdir()
    w = PPO().weights()
    save_skill(skill_path(tmp_path, 0), w, 12)
    save_skill(skill_path(tmp_path, 1), w, 24)
    write_json(tmp_path / "progress.json", dict(skills=[{}, {}]))
    path = tmp_path / "bundle.npz"
    export(tmp_path, path, limit=20)
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {"lengths", *(f"w{i}" for i in range(6))}
    result, _ = policy(path)
    assert [n for _, n in result] == [12, 8]
    for actor, _ in result:
        for old, new in zip(w, actor, strict=True):
            np.testing.assert_array_equal(old, new)


def test_clockless_ppo_ignores_elapsed_time_after_update():
    from actor import TIMES

    torch.manual_seed(9)
    model = PPO()
    with torch.no_grad():
        model.pi[0].weight[:, 112:].zero_()
    gen = np.random.default_rng(451)
    x = gen.uniform(-1, 1, size=(90, 128)).astype(np.float32)
    x[:, 112:] = 0
    w = model.weights()
    actions = np.array([pick(predict(w, o), gen.random(4)) for o in x[:-1]])
    model.update([(x, actions, gen.normal(size=89), np.arange(89) == 88)])
    w = model.weights()
    assert np.count_nonzero(w[0][112:]) == 0
    y = predict(w, x)
    x[:, 112:] = TIMES[100:190]
    np.testing.assert_array_equal(y, predict(w, x))
