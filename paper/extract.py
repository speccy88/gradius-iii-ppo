"""Extract supplementary measurements from a local study checkout without executing its code."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

RACINE = Path(__file__).resolve().parent


def lire(chemin):
    return json.loads(chemin.read_text(encoding="utf-8"))


def table(chemin):
    with chemin.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def choisir(entree, cles):
    return {k: entree[k] for k in cles.split()}


def perturbations(mesures, trace):
    """Compare les appuis utiles de chaque réussite aux commandes de référence."""

    def empreinte(actions):
        return hashlib.sha256(
            b"".join(int(a).to_bytes(2, "little") for a in actions)
        ).hexdigest()

    reference = [ligne[0] for ligne in trace["data"]]
    lignes = []
    for modele in ("campagne", "reperes"):
        essais = lire(mesures / "robustness" / f"stress-{modele}.json")["trials"]
        base = essais[0]
        assert len(essais) == 23 and base["scenario"] == "standard" and base["cleared"]
        for i, e in enumerate(essais):
            r = choisir(
                e, "scenario menu_delay pause hold_at hold cue_wait steps cleared"
            )
            r["modele"] = modele
            if e["cleared"] and modele == "reperes":
                assert e["same_ram"] and e["score"] == base["score"]
                actions = reference
                if e["scenario"] == "hold":
                    j = e["hold_at"] - 1
                    assert e["hold_applied"] and e["hold"] == 4
                    assert j > 0 and actions[j - 1] == actions[j]
                    r["masque_repete"] = actions[j]
                    actions = actions[:j] + actions[j + 1 :]
                else:
                    assert e["scenario"] in ("opening", "standard")
                    assert e["start_sha256"] == base["start_sha256"]
                assert empreinte(actions) == e["actions_sha256"]
                r["commandes_equivalentes"] = True
            elif i and e["cleared"]:
                raise ValueError("Réussite supplémentaire à examiner")
            lignes.append(r)
    return lignes


def donnees(depot):
    preuves = depot / "output/evidence"
    mesures = depot / "mesures"
    production = mesures / "production/reperes"
    controle = lire(preuves / "controle-reperes.json")
    audit = lire(preuves / "audit-reperes.json")
    provenance = lire(preuves / "provenance-reperes.json")
    port = lire(preuves / "portabilite.json")
    trace = lire(depot / "docs/media/trace.json")
    historique = lire(preuves / "fenetre-visuelle.json")
    temporel = lire(preuves / "campagne.json")["checkpoints"][0]
    general = lire(preuves / "audit-4032000.json")
    calculs = lire(depot / "research/neural-examples.json")
    journal = [
        json.loads(ligne)
        for ligne in (production / "campagne-journal.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    seances = table(production / "campagne-sessions.csv")
    etude = lire(RACINE / "study.json")
    assert trace["frames"] == controle["recorded_frames"]
    assert all(
        trace["data"][max(0, int(numero) - 17) : int(numero)] == v
        for numero, v in etude["actions"].items()
    )
    assert all(
        audit["exits"][i]["step"] == r["start"] + r["length"]
        for i, r in enumerate(provenance["networks"])
    )
    assert (
        historique["after_menus_frames"]
        == temporel["step"] * 4
        == 4 * general["steps"]
        == 6000
    )
    # La dernière mise à jour d'un essai ne présume pas de son résultat.
    ouverts = {r["trial"] for r in journal if r["event"] == "update"}
    acceptes = {r["attempt"]: r for r in journal if r["event"] == "accepted"}
    repris = {r["trial"] for r in journal if r["event"] == "retry"}
    assert not set(acceptes) & repris
    assert ouverts == set(range(provenance["trials"]))
    sans_decision = sorted(ouverts - set(acceptes) - repris)
    assert all(t in [int(s["last_trial"]) for s in seances] for t in sans_decision)
    for acteur in provenance["networks"]:
        r = acceptes[acteur["trial"]]
        assert (r["gate"], r["steps"], r["update"]) == (
            acteur["gate"],
            acteur["start"] + acteur["length"],
            acteur["selected_update"],
        )
    assert (
        Counter(r["event"] for r in journal)
        == lire(RACINE / "appendix.json")["journal_counts"]
    )
    # Les mesures archivées sont agrégées sans effectuer de nouvel entraînement.
    temps = []
    for materiel in lire(RACINE / "appendix.json")["fixed_ms"]:
        machine = materiel["platform"]
        appareil = materiel["device"]

        def selection(r):
            return r["host"] == machine and r["device"] == appareil

        apparie = [
            r
            for r in table(mesures / "series/essais.csv")
            if selection(r) and r["paired"] == "True"
        ]
        fixes = [
            r
            for r in table(mesures / "benchmarks/short-runs.csv")
            if selection(r) and r["suite"] == "fixed" and r["warmup"] == "False"
        ]
        t = {
            "device": appareil,
            "platform": machine,
            "interactif": [
                choisir(r, "seed decisions updates wall_s collect_ms update_ms dps")
                for r in apparie
            ],
        }
        for cle, n in [("large512", 80), ("large8192", 5)]:
            selectionnes = [r for r in fixes if r["case"] == cle]
            assert len(selectionnes) == 12 and all(
                int(r["gradient_steps"]) == n and int(r["transitions"]) == 8192
                for r in selectionnes
            )
            t[cle] = [float(r["update_ms"]) for r in selectionnes]
        temps.append(t)
    appariement = table(mesures / "series/appariement.csv")
    assert (
        sum(r["same_input"] == "True" for r in appariement) == 134
        and len(appariement) == 900
    )
    # Une ligne par segment suffit pour recalculer les distributions de durées et d'écarts.
    segments = [
        [
            r["start"],
            r["length"],
            r["target"],
            r["trial"],
            r["selected_update"],
            *r["gate"],
        ]
        for r in provenance["networks"]
    ]
    # Nombre de réseaux temporisés identiques avant la première différence de poids.
    serie_a, serie_b = [
        lire(preuves / f"{nom}.json")["networks"]
        for nom in ("provenance", "provenance-variante")
    ]
    borne = next(
        i
        for i, (a, b) in enumerate(zip(serie_a, serie_b))
        if a["weights_sha256"] != b["weights_sha256"]
    )
    assert all(
        (a["length"], a["start"]) == (b["length"], b["start"])
        for a, b in zip(serie_a[:borne], serie_b[:borne], strict=True)
    )
    trajet = lire(preuves / "reperes.json")
    communs = sorted(trajet.keys() & audit.keys())
    assert all(trajet[k] == audit[k] for k in communs)
    assert all(trajet[k] == controle[k] for k in ("score", "deaths", "next_tour"))
    assert etude["gate"] == audit["exits"][etude["gate"]["index"]]
    return {
        "version": 2,
        "prefixe_temporise": {"acteurs": borne, "decisions": serie_a[borne]["start"]},
        "controle": choisir(audit, "steps networks finished score deaths spare")
        | choisir(controle, "levels_cleared"),
        "perturbations": perturbations(mesures, trace),
        "seances": [
            {
                k: int(r[k])
                for k in "first_trial last_trial retained span guard workers per_worker start_step ppo_samples".split()
            }
            | {"parois": r["terrain"] == "True"}
            for r in seances
        ],
        "essais_sans_decision": sans_decision,
        "retour_manuel": choisir(
            next(r for r in journal if r["event"] == "revisit"), "count covered steps"
        ),
        "interruption": choisir(
            next(r for r in journal if r["event"] == "stalled"), "record steps"
        ),
        "segments_colonnes": "début, longueur, cible, essai, mise à jour retenue, région, sens, double du seuil",
        "segments": segments,
        "images": choisir(trace, "start boot")
        | choisir(audit, "frames cue_wait extra_passive_frames rgb565_frames")
        | {"film": trace["frames"]},
        "tour_suivant": controle["next_tour"],
        "niveaux": [
            {
                k: int(r[k])
                for k in "level after_step through_step spare_end score_end".split()
            }
            for r in table(production / "niveaux.csv")
        ],
        "fenetre": {
            "images": historique["after_menus_frames"],
            "scores": [
                historique["phase7"]["score"],
                general["score"],
                temporel["score"],
                historique["visual"]["score"],
            ],
        },
        "premiere_transition": {str(n): trace["data"][n - 1] for n in [1, 45, 46]},
        "reseau": {
            k: choisir(calculs[k], "logits mask choice first actor inputs w0 b0")
            for k in ["1", "13571", "13572"]
        },
        "portabilite": choisir(
            port,
            "prior_inputs first_different_action selected_target_relative original_first_death_athena corrected_match",
        ),
        "chronometrages": temps,
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O to enable assertions.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("depot", type=Path)
    a = p.parse_args()
    d = donnees(a.depot.resolve())
    sortie = RACINE / "complements.json"
    sortie.write_text(
        json.dumps(d, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print("Measurements saved to", sortie.name)
