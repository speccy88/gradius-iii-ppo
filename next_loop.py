"""Bootstrap further PPO exercises only after a verified, unbroken first loop.

The saved state is used to train the continuation. The exported player can
only get to the second loop by playing through the first loop from power-on.
"""

import argparse
import hashlib
import json
from pathlib import Path

from campaign import anchor_path, write_json
from evaluate import play, policy
from game import HASH, died, score
from provenance import digest


def prepare(run, first, ref, proof):
    if run.exists() and any(run.iterdir()):
        raise ValueError("Provide an empty directory for new training")
    result = json.loads(ref.read_text())
    source = json.loads(proof.read_text())
    if (
        digest(first) != source["model_sha256"]
        or HASH != source["rom_sha256"]
        or source["decisions"] != result["steps"]
        or result["deaths"]
        or result["mode"] != 15
        or result["loop_byte"] != 1
    ):
        raise ValueError("First-loop evidence mismatch")
    length = result["steps"]
    credits = result["extra_passive_decisions"]
    if not 0 < credits <= 3000:
        raise ValueError("Unexpected end credits length")
    state = {}

    def inspect(step, g):
        if step < length:
            return
        if (
            g.r[0x70] != 15
            or g.r[0x88] != 1
            or died(g.r)
            or score(g.r) != result["score"]
            or g.r[0x7C] != result["spare"]
        ):
            raise ValueError(f"Unexpected state during the end credits at {step}")
        if step == length + credits:
            if g.r[0x72] != 8:
                raise ValueError("Unexpected transition to the new round")
            state["data"] = g.save()
            state["ram"] = hashlib.sha256(g.mem).hexdigest()

    observed = play(*policy(first), frames=inspect, extra=credits)
    for key in (
        "actions_sha256",
        "ram_sha256",
        "steps",
        "deaths",
        "score",
        "spare",
        "mode",
        "loop_byte",
    ):
        if observed[key] != result[key]:
            raise ValueError(f"First loop mismatch for {key}")
    info = dict(
        rom_sha256=HASH,
        first=dict(name=first.name, sha256=source["model_sha256"], decisions=length),
        actions_sha256=observed["actions_sha256"],
        anchor_sha256=hashlib.sha256(state["data"]).hexdigest(),
        credits=dict(
            duration=credits,
            expected_score=result["score"],
            before=result["ram_sha256"],
            after=state["ram"],
        ),
    )
    destination = anchor_path(run, 0)
    destination.parent.mkdir(exist_ok=True, parents=True)
    write_json(run / "parent.json", info)
    destination.write_bytes(state["data"])
    return info


def link(parent, second, path):
    if path.suffix != ".json" or path.parent.resolve() != second.parent.resolve():
        raise ValueError("Keep the manifest and both sets of weights together")
    meta = json.loads(parent.read_text())
    if meta["rom_sha256"] != HASH or second.suffix != ".npz":
        raise ValueError("Incompatible continuation")
    networks, _ = policy(second)
    steps = sum(n for _, n in networks)
    if steps <= 0:
        raise ValueError("No continuation")
    manifest = dict(
        format="gradius-two-loops-v1",
        first=meta["first"],
        credits=meta["credits"],
        second=dict(name=second.name, sha256=digest(second), decisions=steps),
    )
    tmp = path.with_suffix(".partial.json")
    write_json(tmp, manifest)
    policy(tmp)
    tmp.replace(path)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="action", required=True)
    init = subs.add_parser("prepare")
    init.add_argument("run", type=Path)
    init.add_argument("--first", type=Path, default=Path("output/models/campagne.npz"))
    init.add_argument("--ref", type=Path, default=Path("output/evidence/campagne.json"))
    init.add_argument(
        "--proof", type=Path, default=Path("output/evidence/provenance.json")
    )
    pair = subs.add_parser("link")
    pair.add_argument("parent", type=Path)
    pair.add_argument("second", type=Path)
    pair.add_argument("output", type=Path)
    pair.add_argument("--provenance", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare(args.run, args.first, args.ref, args.proof)
    else:
        result = link(args.parent, args.second, args.output)
        if args.provenance:
            active = sum(result[k]["decisions"] for k in ("first", "second"))
            write_json(
                args.provenance,
                dict(
                    model_sha256=digest(args.output),
                    active_decisions=active,
                    decisions=active + result["credits"]["duration"],
                    **json.loads(args.parent.read_text()),
                    second=result["second"],
                ),
            )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
