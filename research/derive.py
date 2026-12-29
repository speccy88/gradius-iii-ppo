"""Recompute study tables from the released results, without running a game.
The historical rows are transcriptions of the October illustrated report, p. 5.
"""

from collections import Counter
from pathlib import Path
from statistics import mean, median
from math import exp
import csv, json
from check_robustness import inspect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research"
LOGS = ROOT / "mesures"
EV = ROOT / "output/evidence"


def read(p):
    return json.loads(p.read_text())


def evidence(name):
    return read(EV / (name + ".json"))


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def store(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def table(name, data):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def hardware():
    raw = rows(LOGS / "series/essais.csv")
    matched = [r for r in raw if r["paired"] == "True"]
    assert len(matched) == 12 and len(raw) == 16
    assert all(
        (int(r["decisions"]), int(r["updates"])) == (460800, 300) for r in matched
    )
    devices = {}
    output = []
    for host, acc in [("mac-m2", "mps"), ("athena-rtx2060s", "cuda")]:
        for device in ["cpu", acc]:
            group = sorted(
                [r for r in matched if r["host"] == host and r["device"] == device],
                key=lambda r: r["seed"],
            )
            assert [r["seed"] for r in group] == ["110021", "220033", "330037"]
            key = ("m2-" if host == "mac-m2" else "pc-") + device
            x = {
                k: [float(r[k]) for r in group]
                for k in ["wall_s", "dps", "collect_ms", "update_ms", "last_score"]
            }
            devices[key] = x
            output.append(
                dict(
                    group=key,
                    n=len(group),
                    median_seconds=round(median(x["wall_s"]), 2),
                    median_dps=round(median(x["dps"]), 2),
                    min_dps=min(x["dps"]),
                    max_dps=max(x["dps"]),
                    collection_seconds=round(median(x["collect_ms"]) / 1000, 2),
                    update_seconds=round(median(x["update_ms"]) / 1000, 2),
                    median_final_score=median(x["last_score"]),
                )
            )
    table("hardware.csv", output)
    return output


def stages():
    ev = evidence("audit-reperes")
    proof = evidence("provenance-reperes")
    movie = read(ROOT / "docs/media/trace.json")
    records = rows(LOGS / "production/reperes/niveaux.csv")
    journal = [
        json.loads(line)
        for line in (LOGS / "production/reperes/campagne-journal.jsonl")
        .read_text()
        .splitlines()
    ]
    order = [int(r["stage_index"]) for r in records]
    stage = lambda index: order.index(index)
    path = []
    jobs = [Counter() for r in records]
    before = 0
    for r in journal:
        # Attribute each practice attempt to the actual stage at its starting anchor.
        # This recovers work on discarded paths as well as the retained line.
        current = stage(path[-1]["mark"]["stage_index"]) if path else 0
        counts = jobs[current]
        assert r["samples"] >= before
        counts["samples"] += r["samples"] - before
        before = r["samples"]
        kind = r["event"]
        if kind == "update" and r["j"] == 1:
            assert r["i"] == len(path)
            counts["attempts"] += 1
        if kind == "retry":
            counts["retries"] += 1
        if kind == "accepted":
            assert len(path) == r["index"]
            counts["acceptances"] += 1
            path.append(r)
        elif kind in ("backtrack", "revisit"):
            counts["backtracks"] += 1
            counts["discarded"] += r["count"]
            assert sum(m["length"] for m in path[-r["count"] :]) == r["covered"]
            del path[-r["count"] :]
    for a, b in zip(path, proof["networks"], strict=True):
        assert a["attempt"] == b["trial"] and a["steps"] == b["start"] + b["length"]
    assert before == proof["ppo_samples"]
    assert sum(c["retries"] for c in jobs) == proof["retries"]
    assert sum(c["attempts"] for c in jobs) == proof["trials"]
    assert sum(c["backtracks"] for c in jobs) == proof["backtracks"]
    assert sum(c["discarded"] for c in jobs) == proof["abandoned_segments"]
    out = []
    for i, (r, job) in enumerate(zip(records, jobs)):
        a, b = int(r["after_step"]), int(r["through_step"])
        changes = [x for x in ev["exits"] if a < x["step"] <= b]
        assert len(changes) == int(r["visual_exits"])
        assert movie["data"][b - 1][3] == int(r["score_end"])
        assert sum(e["sign"] > 0 for e in changes) == int(r["rising"])
        assert b - a == int(r["decisions"])
        interval = movie["data"][a:b]
        out.append(
            dict(
                stage=i + 1,
                start=int(r["movie_start_ms"]),
                decisions=b - a,
                score=int(r["score_end"]),
                gain=int(r["score_gain"]),
                exits=len(changes),
                rising=int(r["rising"]),
                falling=int(r["falling"]),
                distinct_tiles=int(r["distinct_tiles"]),
                attempts=job["attempts"],
                retries=job["retries"],
                accepted=job["acceptances"],
                backtracks=job["backtracks"],
                discarded=job["discarded"],
                practice_decisions=job["samples"],
                b_presses=sum(bool(k[0] & 1) for k in interval),
                y_presses=sum(bool(k[0] & 2) for k in interval),
                a_presses=sum(bool(k[0] & 256) for k in interval),
            )
        )
    table("stages.csv", out)
    return out


def compute():
    d = {}
    old = read(ROOT / "supplied/gradius-rl/phase7_corrected_eval.json")
    d["early"] = [0, 480, 1500, 1400, 8200, 8300, 10200, 5900, 8900, 9100]
    assert d["early"][6] == old["deterministic"]["score"]
    d["early_samples"] = old["stochastic"]["scores"]
    assert mean(d["early_samples"]) == 9340
    d["general"] = []
    d["ablation"] = []
    for n in [806400, 1440000, 2937600, 4032000]:
        r = evidence("reference-" + str(n))
        d["general"].append([r["det"], mean(r["sto"]["scores"])])
        g = evidence("ablation-" + str(n))["groups"]
        d["ablation"].append(
            [
                mean(g[k]["stochastic"]["scores"])
                for k in ["intact", "no_objects", "no_clock"]
            ]
        )
    d["window"] = evidence("controle-reperes")["reference_window"]
    d["level1_entry"] = next(
        i["step"] for i in evidence("niveau-1")["events"] if i["stage_index"] == 1
    )
    d["runs"] = []
    for file, extra in [
        ("campagne", ""),
        ("variante-athena", "-variante"),
        ("reperes", "-reperes"),
    ]:
        game = evidence(file)
        audit = evidence("provenance" + extra)
        d["runs"].append(
            [
                game["score"],
                game["deaths"],
                game["spare"],
                game["steps"],
                audit["segments"],
                audit["ppo_samples"],
            ]
        )
    d["stages"] = stages()
    d["hardware"] = hardware()
    d["robustness"] = inspect()
    d["sessions"] = rows(LOGS / "production/reperes/chronologie.csv")
    audit = evidence("audit-reperes")
    d["probes"] = audit["same_state_probes"]
    d["gate"] = audit["exits"][318]
    d["brightness"] = audit["brightness"][13526:13571]
    assert (
        d["gate"]["step"] == 13571
        and d["gate"]["boundary"] == d["brightness"][-1]
        and max(d["brightness"][:-1]) == d["gate"]["previous_extreme"]
    )
    d["actions"] = {}
    live = read(ROOT / "docs/media/trace.json")["data"]
    for t in [
        1,
        45,
        861,
        1170,
        2120,
        4180,
        5320,
        7870,
        9700,
        12000,
        13570,
        13571,
        13572,
        14330,
        16840,
        17330,
        20350,
        22050,
        23437,
        24020,
        25000,
        25350,
        26830,
        30403,
        33430,
        35500,
        37200,
        37892,
    ]:
        d["actions"][str(t)] = live[max(0, t - 17) : t]
    d["practice_seconds"] = round(
        sum(float(k["estimated_seconds"]) for k in d["sessions"]), 2
    )
    d["active_hz"] = 21477272 / 357366
    d["neural"] = {}
    if (OUT / "neural-examples.json").is_file():
        samples = read(OUT / "neural-examples.json")
        for t in ("1", "45", "13571", "13572"):
            ex = samples[t]
            logits = ex["logits"]
            top = []
            for start, end in [(0, 9), (9, 11), (11, 13), (13, 15)]:
                p = [exp(z) for z in logits[start:end]]
                top.append([round(100 * z / sum(p), 5) for z in p])
            d["neural"][t] = dict(
                actor=ex["actor"],
                xy=ex["before"],
                after=ex["after"],
                choice=ex["choice"],
                probabilities=top,
                sample_inputs=ex["inputs"][:8],
                example_units=ex["first"][:4],
                example_hidden=ex["second"][:4],
                example_dot=sum(x * y for x, y in zip(ex["w0"], ex["inputs"])),
                example_bias=ex["b0"],
            )
    store("study.json", d)


if __name__ == "__main__":
    compute()
