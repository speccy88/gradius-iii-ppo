"""Matched trial controls are independent of host timing and active CPU count."""

import numpy as np

from perf_quality import conditions
from perf_series import SEEDS, HOSTS, order
from train import fingerprint
from watch import viewing_options


def test_counterbalanced_device_order():
    for host, gpu in HOSTS.items():
        devices = [order(host, seed) for seed in SEEDS]
        assert devices == [("cpu", gpu), (gpu, "cpu")] * 3
    assert len(SEEDS) == len(set(SEEDS)) == 6


def test_reference_cases_are_distinct():
    cases = conditions()
    assert len(cases) == len(set(cases)) == 42
    assert cases[0] == ("reference", 0, None)
    assert all((not pause) or (seed is None) for _, pause, seed in cases)
    assert [seed for name, _, seed in cases if name == "phase7"] == list(
        range(100, 105)
    )


def test_batched_input_hash_detects_order_and_reward_changes():
    trajectory = (np.arange(4), np.ones(2), np.zeros(2))
    other = tuple(a.copy() for a in trajectory)
    assert fingerprint([trajectory]) == fingerprint([other])
    other[2][1] = 1
    assert fingerprint([other]) != fingerprint([trajectory])
    assert fingerprint([trajectory, other]) != fingerprint([other, trajectory])


def test_chapter_index_is_bound_to_the_network_file(tmp_path):
    import json
    import hashlib

    model = tmp_path / "campagne.npz"
    model.write_bytes(b"test")
    assert viewing_options(model, tmp_path) == ({}, 0)
    (tmp_path / "provenance.json").write_text(
        json.dumps(
            {"model_sha256": hashlib.sha256(b"test").hexdigest(), "decisions": 12}
        )
    )
    (tmp_path / "campagne.json").write_text(
        json.dumps({"steps": 12, "actions_sha256": "xyz", "extra_passive_decisions": 4})
    )
    (tmp_path / "chapitres.json").write_text(
        json.dumps(
            {"source_actions": "xyz", "entries": [{"title": "Niveau 1", "step": 0}]}
        )
    )
    assert viewing_options(model, tmp_path) == ({"Niveau 1": 0}, 4)
    model.write_bytes(b"modified")
    assert viewing_options(model, tmp_path) == ({}, 0)
