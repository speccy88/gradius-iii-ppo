import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from evaluate import Credits, policy
from game import HASH
from next_loop import link
from provenance import digest


def test_passive_gap_checks_both_boundaries_and_prohibits_play():
    ram = bytearray(0x2000)
    ram[0x70] = 15
    ram[0x88] = 1
    ram[0x1F45] = 0x12
    g = SimpleNamespace(mem=ram, r=ram)
    first = hashlib.sha256(ram).hexdigest()
    ram[0x72] = 8
    last = hashlib.sha256(ram).hexdigest()
    gap = Credits(10, 1200, first, last)
    with pytest.raises(ValueError):
        gap.verify(g, 0)
    gap.verify(g, 10)
    ram[0x72] = 0
    gap.verify(g, 0)
    with pytest.raises(ValueError):
        gap.verify(g, 10)
    ram[0x70] = 6
    with pytest.raises(ValueError):
        gap.verify(g, 5)


def test_dual_policy_binds_files_by_hash_and_length(tmp_path):
    a = tmp_path / "a.npz"
    b = tmp_path / "b.npz"
    parent = tmp_path / "parent.json"
    model = tmp_path / "test.json"
    for p, n in ((a, 25), (b, 5)):
        np.savez(p, lengths=[n], **{f"w{i}": np.zeros((1, 2)) for i in range(6)})
    parent.write_text(
        json.dumps(
            dict(
                rom_sha256=HASH,
                first=dict(name=a.name, sha256=digest(a), decisions=25),
                credits=dict(duration=10, expected_score=0, before="abc", after="xyz"),
            )
        )
    )
    spec = link(parent, b, model)
    parts, _ = policy(model)
    assert [s for _, s in parts] == [25, 10, 5]
    assert isinstance(parts[1][0], Credits)
    spec["second"]["decisions"] = 77
    model.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="length"):
        policy(model)
    spec["second"]["name"] = "../b.npz"
    model.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="local"):
        policy(model)
    spec["second"]["name"] = "b.npz"
    model.write_text(json.dumps(spec))
    b.write_bytes(b"broken")
    with pytest.raises(ValueError, match="hash"):
        policy(model)


def test_dual_chapters_skip_temporary_reset():
    from chapters import chapter_data

    data = dict(
        menu_frames=4000,
        steps=91,
        extra_passive_decisions=15,
        events=[
            dict(step=i, stage_index=k, loop_byte=b, mode=m, score=i * 100, spare=3)
            for i, k, b, m in [
                (2, 0, 0, 6),
                (21, 1, 0, 6),
                (38, 0, 1, 14),
                (39, 0, 1, 15),
                (53, 0, 1, 15),
                (54, 0, 0, 3),
                (55, 0, 1, 3),
                (63, 0, 1, 6),
                (70, 1, 1, 6),
                (90, 0, 2, 14),
                (91, 0, 2, 15),
            ]
        ],
    )
    rows, _ = chapter_data(data, 90, 53)
    assert [r["step"] for r in rows] == [None, 0, 21, 38, 53, 70, 90]
    assert rows[4]["title"] == "Difficile · Niveau 1"
    assert rows[4]["score"] == 5300
    with pytest.raises(ValueError):
        chapter_data(data, 90, 55)
