"""Check the data and screenshots offline. Pass a PDF path to also test the document."""

import argparse
import csv
import json
import re
import struct
from collections import Counter
from math import exp, isclose, tanh
from pathlib import Path
from statistics import mean, median
from unicodedata import normalize

from PIL import Image

RACINE = Path(__file__).resolve().parent


def lire(nom):
    return json.loads((RACINE / (nom + ".json")).read_text(encoding="utf-8"))


def proche(x, y, tolerance=1e-6):
    if not isclose(x, y, abs_tol=tolerance, rel_tol=0):
        raise AssertionError(f"{x} and {y} differ by more than {tolerance}")


def premiers_essais(d):
    """Pages 3 to 9. Byte order is a conditional reconstruction."""
    boutons = lire("calibration")
    assert (
        boutons["ready"] == boutons["button-y"] == dict(meter=2, weapon=0, score=1000)
    )
    assert boutons["button-a"] == dict(meter=0, weapon=11, score=1000)
    camera = lire("camera")
    assert camera["raw_shape"] == [224, 256, 3] and camera["shape"] == [4, 84, 84]
    matrices = camera["stack"]
    assert len(matrices) == 4 and all(
        len(m) == 84 and all(len(ligne) == 84 for ligne in m) for m in matrices
    )
    changements = [
        sum(x != y for a, b in zip(avant, apres) for x, y in zip(a, b))
        for avant, apres in zip(matrices, matrices[1:])
    ]
    assert changements == camera["changed"] == [223, 269, 216]
    taille, canaux, pas, champ, total = 84, 4, 1, 1, 0
    for filtre, sorties, avance, attendu in [
        (8, 32, 4, 20),
        (4, 64, 2, 9),
        (3, 64, 1, 7),
    ]:
        taille = (taille - filtre) // avance + 1
        assert taille == attendu
        champ += (filtre - 1) * pas
        pas *= avance
        total += sorties * (canaux * filtre**2 + 1)
        canaux = sorties
    dense = 512 * (canaux * taille**2 + 1)
    assert champ == 36 and dense == 1_606_144 and total + dense + 16 * 513 == 1_692_336
    octets = (0x00, 0x02, 0x01)

    def decoder(o):
        return sum((10 * (v >> 4) + (v & 15)) * 100**i for i, v in enumerate(o))

    scores = [decoder(octets), decoder(octets[::-1])]
    assert scores == [10200, 201] and [(s - 9900) / 100 for s in scores] == [3, -96.99]
    assert len(d["early_samples"]) == 5 and sum(d["early_samples"]) == 46700
    assert mean(d["early_samples"]) + d["early"][6] == 19540
    print("p. 3–9    Calibration, four frames, initial network and historical scores")


def reseau(d, c):
    """Recompute a hidden unit and the four distributions from logits."""
    directions = (0, 16, 144, 128, 160, 32, 96, 64, 80)
    assert 16 + 8 + 5 * 8 + 2 * 8 * 3 == 112 and 113 * 64 + 65 * 64 + 65 * 15 == 12367
    for cle, r in c["reseau"].items():
        exemple = d["neural"][cle]
        assert (
            r["actor"] == exemple["actor"] and len(r["w0"]) == len(r["inputs"]) == 112
        )
        produit = sum(x * w for x, w in zip(r["inputs"], r["w0"], strict=True))
        proche(produit, exemple["example_dot"])
        proche(tanh(produit + r["b0"]), exemple["example_units"][0])
        z = r["logits"]
        assert len(z) == 15
        choix = []
        for groupe, p in zip(
            [z[:9], z[9:11], z[11:13], z[13:]], exemple["probabilities"], strict=True
        ):
            e = [exp(u - max(groupe)) for u in groupe]
            for v, ref in zip(e, p, strict=True):
                proche(100 * v / sum(e), ref, 0.000025)
            choix.append(groupe.index(max(groupe)))
        assert choix == r["choice"] == exemple["choice"]
        direction, b, y, a = choix
        masque = directions[direction] + b + 2 * y + 256 * a
        assert masque == r["mask"] == d["actions"][cle][-1][0]
    # Campaign settings and illustrative example values.
    delta = 1 + 0.997 * 3 - 2
    avantage = delta + 0.997 * 0.965 * (4 - 3)
    assert [round(v, 3) for v in [delta, avantage, 2 + avantage]] == [
        1.991,
        2.953,
        4.953,
    ]
    q = 0.3 / 0.2
    for a, attendu in [(1, 1.2), (-1, -1.5)]:
        proche(min(q * a, max(0.8, min(1.2, q)) * a), attendu)
    proche(0.35 + 0.2 * (300 / 100 + 4 + 0.03), 1.756)
    avant, objets, temps = d["ablation"][-1]
    assert [round(100 * (1 - v / avant), 1) for v in (objets, temps)] == [82.2, 4.3]
    print("p. 12–18  Hidden unit, probabilities, bitmasks, advantage, PPO and ablations")


def image(n, coin):
    """Recover RGB565 components from the high bits of the PNG."""
    x, y = coin
    with Image.open(RACINE / "shots" / f"{n}.png") as capture:
        assert capture.size == (256, 224)
        pixels = capture.convert("RGB").crop((x, y, x + 8, y + 8))
        return sum(
            2 * (r >> 3) + (v >> 2) + 2 * (b >> 3)
            for r, v, b in pixels.get_flattened_data()
        )


def seuils(d, c, a):
    def fp32(v):
        return struct.unpack("!f", struct.pack("!f", v))[0]

    assert c["prefixe_temporise"] == dict(acteurs=679, decisions=24321)
    port = c["portabilite"]
    cibles = [port["selected_target_relative"][k] for k in ("mac", "athena")]
    assert all(100 * x + 65 * y == 8290 for x, y in cibles)
    k = fp32(0.65)
    deux = [fp32(x + fp32(k * y)) for x, y in cibles]
    un = [fp32(x + k * y) for x, y in cibles]
    assert [round(t, 6) for t in deux] == [82.900002, 82.899994] and un[0] == un[1]
    assert port["original_first_death_athena"] - port["first_different_action"] == 448
    assert port["corrected_match"]
    seg = c["segments"]
    assert len(seg) == 1050 and seg[0][0] == 0 and seg[-1][0] + seg[-1][1] == 37916
    assert all(p[0] + p[1] == q[0] for p, q in zip(seg, seg[1:]))
    assert Counter(str(s[1] - s[2]) for s in seg) == a["exit_offset_histogram"]
    assert len(set(s[5] for s in seg)) == a["unique_tiles"] == 576
    assert [f(s[1] for s in seg) for f in (min, median, max)] == a["duration_range"]
    g = d["gate"]
    i = g["index"]
    assert i == 318 and seg[i][5:] == [g["tile"], g["sign"], g["twice_threshold"]]
    assert g["step"] == seg[i + 1][0] == 13571
    coin = (8 * (g["tile"] % 32), 8 * (g["tile"] // 32))
    assert coin == (32, 128)
    s = d["brightness"]
    assert len(s) == 45 and max(s[:-1]) == g["previous_extreme"] == 2574
    assert [image(n, coin) for n in (13570, 13571)] == s[-2:] == [522, 9019]
    seuil2 = max(s[:-1]) + s[-1]
    assert (
        seuil2 == 11593 and all(2 * v < seuil2 for v in s[:-1]) and 2 * s[-1] > seuil2
    )
    assert d["actions"]["13572"][-1][:4] == [131, 22, 140, 141100]
    print(
        "p. 20–22  Rounding, 1,050 segments, tile sums 522 and 9,019, mask 131"
    )


def campagne(d, c, a):
    niveaux = d["stages"]

    def somme(cle):
        return sum(n[cle] for n in niveaux)

    journal = a["journal_counts"]
    assert a["first_update"]["n"] == 4 * 2 * (45 + 28) == 584
    assert (
        a["first_selection"]["cumulative_samples"] == 3 * 584
        and c["segments"][0][4] == 2
    )
    assert (
        somme("attempts") == 1669 and somme("accepted") == journal["accepted"] == 1281
    )
    assert somme("retries") == journal["retry"] == 386
    assert somme("backtracks") == journal["backtrack"] + journal["revisit"] == 43
    assert c["essais_sans_decision"] == [c["seances"][k]["last_trial"] for k in (4, 5)]
    assert somme("accepted") + somme("retries") + len(c["essais_sans_decision"]) == 1669
    assert somme("accepted") - somme("discarded") == somme("exits") == 1050
    assert c["controle"] == dict(
        steps=37916,
        networks=1050,
        finished=True,
        score=391400,
        deaths=0,
        spare=8,
        levels_cleared=10,
    )
    score = 0
    debut = 0
    for k, (v, n) in enumerate(zip(niveaux, c["niveaux"], strict=True), 1):
        score += v["gain"]
        assert v["stage"] == n["level"] == k and score == v["score"] == n["score_end"]
        assert debut == n["after_step"]
        fin = debut + v["decisions"]
        assert fin == n["through_step"]
        seg = [s for s in c["segments"] if debut < s[0] + s[1] <= fin]
        assert len(seg) == v["exits"] == v["rising"] + v["falling"]
        assert sum(s[6] < 0 for s in seg) == v["falling"]
        assert len({s[5] for s in seg}) == v["distinct_tiles"]
        if k == 10:
            assert seg[0][0] < debut and len(seg) == 114 and v["attempts"] == 113
            assert {s[1] for s in seg} == {35, 36} and max(s[4] for s in seg) == 13
        debut = fin
    assert score == 391400 and debut == 37916
    assert c["interruption"]["record"] - c["seances"][3]["start_step"] == 127
    assert c["retour_manuel"] == dict(steps=30403 - 238, covered=238, count=14)
    assert (
        somme("practice_decisions")
        == sum(int(s["ppo_samples"]) for s in d["sessions"])
        == 2356082
    )
    proche(
        sum(float(s["estimated_seconds"]) for s in d["sessions"]), d["practice_seconds"]
    )
    assert round(d["practice_seconds"]) == 31 * 60 + 39
    for s, t in zip(c["seances"], d["sessions"], strict=True):
        assert s["first_trial"] == int(t["first_trial"]) and s["ppo_samples"] == int(
            t["ppo_samples"]
        )
        assert s["retained"] == sum(
            s["first_trial"] <= r[3] <= s["last_trial"] for r in c["segments"]
        )
    assert len(c["seances"]) == 7
    # Screenshots are taken after applying the decision.
    for numero, x1, y1, x2, y2 in [
        (2120, 16, 53, 16, 82),
        (7870, 52, 85, 96, 67),
        (30403, 224, 143, 224, 79),
    ]:
        lignes = d["actions"][str(numero)]
        assert (
            len(lignes) == 17
            and lignes[0][1:3] == [x1, y1]
            and lignes[-1][1:3] == [x2, y2]
        )
    assert d["actions"]["37200"][-1][3] == score and debut - 37200 == 716
    m = c["images"]
    assert m["start"] + m["cue_wait"] == m["boot"] == 4341
    assert m["frames"] == 4 * debut
    assert (
        m["boot"] + m["frames"] + m["extra_passive_frames"]
        == m["film"]
        == m["rgb565_frames"]
        == 162913
    )
    assert (
        c["tour_suivant"]["frames_after_movie"] == 224
        and c["tour_suivant"]["spare"] == 8
    )
    print("p. 23–35  Ten stages, 1,669 attempts, 37,916 decisions and 162,913 frames")


def comparaisons(d, c, a):
    tests = c["perturbations"]
    assert len(tests) == 46
    for nom, condition, succes, total in d["robustness"]:
        selection = [
            t for t in tests if t["modele"] == nom and t["scenario"] == condition
        ]
        assert (
            len(selection) == total and sum(t["cleared"] for t in selection) == succes
        )
    reussis = [r for r in tests if r["cleared"] and r["scenario"] != "standard"]
    assert len(reussis) == 6 and all(
        r["modele"] == "reperes" and r["commandes_equivalentes"] for r in reussis
    )
    assert sorted(r["pause"] for r in reussis if r["scenario"] == "opening") == [
        1,
        4,
        8,
        16,
    ]
    assert all(
        r["cue_wait"] + r["pause"] == 341 for r in reussis if r["scenario"] == "opening"
    )
    assert sorted(r["hold_at"] for r in reussis if r["scenario"] == "hold") == [
        25000,
        35000,
    ]
    graines = set()
    for t, r, f in zip(c["chronometrages"], d["hardware"], a["fixed_ms"], strict=True):
        lignes = t["interactif"]
        assert len(lignes) == r["n"] == 3
        graines.add(tuple(sorted(u["seed"] for u in lignes)))
        assert all(
            int(u["decisions"]) == 460800 and int(u["updates"]) == 300 for u in lignes
        )
        for champ, cle, div in [
            ("dps", "median_dps", 1),
            ("wall_s", "median_seconds", 1),
            ("collect_ms", "collection_seconds", 1000),
            ("update_ms", "update_seconds", 1000),
        ]:
            proche(median(float(u[champ]) for u in lignes) / div, r[cle], 0.00501)
        for cle in ["large512", "large8192"]:
            assert len(t[cle]) == 12
            proche(median(t[cle]), f[cle], 0.000501)
    assert len(graines) == 1 and len(c["chronometrages"]) == 4
    debit = [r["median_dps"] for r in d["hardware"]]
    assert [round((debit[i] / debit[i + 1] - 1) * 100, 1) for i in (0, 2)] == [
        26.9,
        8.0,
    ]
    assert c["fenetre"]["scores"] == [10200, 15000, 12100, 16000]
    assert (
        d["window"]["after_menus"]
        == c["fenetre"]["images"]
        == d["window"]["active_frames"] + 341
        == 6000
    )
    assert round(100 * (d["window"]["score"] / d["early"][6] - 1), 1) == 56.9
    assert round(100 * d["probes"]["different_choice"]["no_objects"] / 37916, 1) == 74.2
    assert [u[0] for u in c["premiere_transition"].values()] == [83, 291, 355]
    assert c["premiere_transition"]["45"] == d["actions"]["45"][-1]
    assert c["premiere_transition"]["46"][:4] == [355, 23, 127, 500]
    print("p. 36–44  46 archived runs, 12 matched trials and 96 timings")


def document(chemin):
    import pymupdf as pdf

    source = (RACINE / "main.tex").read_text(encoding="utf-8")
    feuilles = re.split(r"(?m)^% Page \d+\n", source)[1:]
    with (RACINE / "links.csv").open(encoding="utf-8", newline="") as fichier:
        references = {r["url"] for r in csv.DictReader(fichier) if r["status"] == "200"}
    adresses = set()
    zones = internes = 0
    with pdf.open(chemin) as doc:
        sommaire = doc.get_toc()
        assert len(doc) == len(feuilles) == len(sommaire) == 45
        assert doc.metadata["author"] == "Frédérick Blais"
        for i, (page, bloc, signet) in enumerate(
            zip(doc, feuilles, sommaire, strict=True), 1
        ):
            assert signet[2] == i and signet[1].strip()
            texte = normalize("NFKC", page.get_text())
            assert "�" not in texte and "Sources" in texte
            if i < 45:
                assert re.search(rf"Figure\s+{i}\s*\.", texte), i
                cle = re.search(r"\\drawfig\{([^}]+)\}", bloc).group(1)
                with pdf.open(RACINE / "figures" / (cle + ".pdf")) as f:
                    assert len(f) == 1 and "�" not in f[0].get_text()
                    assert f.metadata["title"].replace("’", "'") == signet[1].replace(
                        "’", "'"
                    ), (i, signet[1])
            if i == 40:
                assert (
                    ".venv/bin/python reperes.py play --full --out tmp/full.json"
                    in texte
                )
            if i == 44:
                assert ".venv/bin/python research/first_handoff.py" in texte
            liens = page.get_links()
            assert all(page.rect.contains(lien["from"]) for lien in liens)
            destinations = set(re.findall(r"\\href\{([^}]+)\}", bloc))
            clics = re.findall(r"\\framezone(?:\{[\d.]+\}){3}\{(\d+)\}", bloc)
            captures = [
                f"https://speccy88.github.io/gradius-iii-ppo/?step={x}" for x in clics
            ]
            urls = {lien["uri"] for lien in liens if "uri" in lien}
            assert urls == destinations | set(captures), (i, urls ^ destinations)
            adresses.update(urls)
            renvois = {int(p) for p in re.findall(r"\\readpage\{(\d+)\}", bloc)}
            assert {lien["page"] + 1 for lien in liens if "page" in lien} == renvois
            internes += len(renvois)
            if clics:
                images = sorted(
                    [
                        pdf.Rect(im["bbox"])
                        for im in page.get_image_info()
                        if (im["width"], im["height"]) == (256, 224)
                    ],
                    key=lambda r: r.x0,
                )
                for rect, url in zip(images, captures, strict=True):
                    assert any(
                        lien.get("uri") == url
                        and (lien["from"] & rect).get_area() / rect.get_area() >= 0.9999
                        for lien in liens
                    ), (i, url)
                    zones += 1
        assert (
            adresses == references
            and len(references) == 108
            and zones == 24
            and internes == 7
        )
        print(
            f"{chemin.name}   45 pages, 44 figures, 45 bookmarks, 108 URLs, {internes} cross-references and {zones} clickable frames"
        )


def main():
    if not __debug__:
        raise SystemExit("Run Python without -O to enable assertions.")
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("pdf", nargs="?", type=Path, help="Compiled PDF to check")
    args = options.parse_args()
    d, c, a = (lire(nom) for nom in ("study", "complements", "appendix"))
    premiers_essais(d)
    reseau(d, c)
    seuils(d, c, a)
    campagne(d, c, a)
    comparaisons(d, c, a)
    if args.pdf:
        document(args.pdf)


if __name__ == "__main__":
    main()
