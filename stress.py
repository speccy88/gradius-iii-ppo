"""Frozen full-game robustness tests. Stop only at game over, exhausted policy or global limit."""

from workers import context
from argparse import ArgumentParser
from pathlib import Path

from evaluate import policy, play
from reperes import read_model, play as visual_play
from campaign import write_json
from provenance import digest
from perf_check import save_rows, check
from verify_result import ORDER


def schedule():
    return [
        ("standard", {}),
        *(("menu", dict(delay=t)) for t in (1, 16, 60)),
        *(("opening", dict(pause=t)) for t in (1, 4, 8, 16)),
        *(
            ("hold", dict(hold_at=t, hold=n))
            for t in (750, 5000, 15000, 25000, 35000)
            for n in (1, 4)
        ),
        *(("sample", dict(seed=k)) for k in range(100, 105)),
    ]


def one(job):
    model, name, method, scenario, opts = job
    if method == "visual":
        r = visual_play(read_model(model), **opts)
    else:
        r = play(*policy(model), **opts)
    stages = [0]
    ending = None
    for e in r["events"]:
        if e["loop_byte"] == 1:
            ending = e["step"]
            break
        stage = e["stage_index"]
        if stage != stages[-1]:
            stages.append(stage)
    return dict(
        model=name,
        method=method,
        scenario=scenario,
        pause=r["pause"],
        menu_delay=r["delay"],
        hold_at=opts.get("hold_at", 0),
        hold=opts.get("hold", 0),
        hold_applied=r.get("hold_applied", False),
        seed=r["seed"],
        cue_wait=r.get("cue_wait", 0),
        start_sha256=r.get("start_sha256"),
        steps=r["steps"],
        first_ending=ending,
        stages=stages,
        score=r["score"],
        deaths=r["deaths"],
        over=r["over"],
        finished=r.get("finished", r["steps"] == 42096),
        transitions=r.get("transitions"),
        cleared=ending is not None and stages == ORDER and not r["over"],
        actions_sha256=r["actions_sha256"],
        ram_sha256=r["ram_sha256"],
    )


def main():
    p = ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--models", type=Path, default=Path("output/models"))
    p.add_argument("--only", choices=["visual", "timed"])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    models = {"timed": "campagne", "visual": "reperes"}
    if a.only:
        models = {a.only: models[a.only]}
    rows = []
    for method, name in models.items():
        model = a.models / f"{name}.npz"
        model_hash = digest(model)
        current = []
        jobs = [(model, name, method, scenario, opts) for scenario, opts in schedule()]
        with context.Pool(a.workers, maxtasksperchild=1) as pool:
            for trial in pool.imap(one, jobs, 1):
                check(not trial["hold"] or trial["hold_applied"], "Unapplied hold")
                if not current:
                    check(
                        trial["cleared"] and trial["deaths"] == 0,
                        "Standard run did not finish",
                    )
                trial["same_actions"] = (
                    not current
                    or current[0]["actions_sha256"] == trial["actions_sha256"]
                )
                trial["same_ram"] = (
                    not current or current[0]["ram_sha256"] == trial["ram_sha256"]
                )
                current.append(trial)
                print(
                    name,
                    len(current),
                    trial["scenario"],
                    trial["score"],
                    trial["deaths"],
                    trial["cleared"],
                    flush=True,
                )
                write_json(
                    a.out / f"stress-{name}.json",
                    dict(model_sha256=model_hash, trials=current),
                )
        rows.extend(current)
    save_rows(a.out / ("stress.csv" if not a.only else f"stress-{a.only}.csv"), rows)


if __name__ == "__main__":
    main()
