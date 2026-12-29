"""Play the policy in real time on a fresh Snes9x core, without using a movie."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from evaluate import compact, play, policy


def viewing_options(model, evidence):
    """Use verified chapter metadata only for the exact policy that produced it."""
    second = model.name == "deux-tours.json"
    if not second and model.name != "campagne.npz":
        return {}, 0
    suffix = "-deux-tours" if second else ""
    measured = "deux-tours" if second else "campagne"
    proof = evidence / f"provenance{suffix}.json"
    report = evidence / f"{measured}.json"
    index = evidence / f"chapitres{suffix}.json"
    if not all(item.is_file() for item in (proof, report, index)):
        return {}, 0
    meta = json.loads(proof.read_text())
    with model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != meta["model_sha256"]:
            return {}, 0
    result = json.loads(report.read_text())
    chapters = json.loads(index.read_text())
    if (
        result["steps"] != meta["decisions"]
        or chapters["source_actions"] != result["actions_sha256"]
    ):
        return {}, 0
    offsets = {
        row["title"]: row["step"]
        for row in chapters["entries"]
        if row["step"] is not None
    }
    return offsets, result.get("extra_passive_decisions", 0)


def video_command(speed):
    fps = speed * 21477272 / 357366
    return [
        "ffplay",
        "-hide_banner",
        "-loglevel",
        "error",
        "-window_title",
        "Gradius III  ·  Joueur PPO  |  Espace  pause     F  plein écran     Q  quitter",
        "-autoexit",
        "-an",
        "-x",
        "768",
        "-y",
        "672",
        "-vf",
        "scale=768:672:flags=neighbor",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb565le",
        "-video_size",
        "256x224",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "model", type=Path, nargs="?", default=Path("output/models/campagne.npz")
    )
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--limit", type=int)
    ap.add_argument(
        "--difficile",
        action="store_true",
        help="Jouer les deux tours, afficher à partir du mode difficile",
    )
    start = ap.add_mutually_exclusive_group()
    start.add_argument(
        "--from-step",
        type=int,
        default=0,
        help="Décisions à calculer en accéléré avant de montrer les images",
    )
    start.add_argument(
        "--niveau",
        type=int,
        help="Afficher à partir du niveau indiqué, sans sauvegarde",
    )
    start.add_argument(
        "--finale",
        action="store_true",
        help="Afficher la fin du dernier combat et le générique",
    )
    ap.add_argument(
        "--extra",
        type=int,
        help="Décisions sans commande après la partie, 0 pour omettre le générique",
    )
    ap.add_argument("--seed", type=int)
    ap.add_argument(
        "--boot", action="store_true", help="Montrer aussi le démarrage et les menus"
    )
    args = ap.parse_args()
    if args.difficile:
        if args.model != Path("output/models/campagne.npz") or args.from_step:
            ap.error("Choisir --difficile sans autre modèle ni --from-step")
        args.model = Path("output/models/deux-tours.json")
        if not args.model.is_file():
            ap.error("Le second tour n’a pas été entraîné dans cette livraison.")
        if args.niveau is None and not args.finale:
            args.niveau = 1
    if args.speed <= 0:
        ap.error("La vitesse doit être positive")
    offsets, passive = viewing_options(args.model, Path("output/evidence"))
    if args.niveau is not None or args.finale:
        if args.seed is not None or not offsets:
            ap.error(
                "Les niveaux indexés demandent le modèle de campagne vérifié en mode déterministe"
            )
        if args.finale:
            args.from_step = max(0, offsets["Fin de partie et générique"] - 450)
        else:
            key = ("Difficile · " if args.difficile else "") + f"Niveau {args.niveau}"
            if key not in offsets:
                ap.error("Ce niveau est absent de la partie vérifiée")
            args.from_step = offsets[key]
    if args.extra is None:
        args.extra = passive if args.limit is None and args.seed is None else 0
    skills, meta = policy(args.model, args.limit)
    length = sum(n for _, n in skills)
    if not 0 <= args.from_step < min(args.limit or length, length) or args.extra < 0:
        ap.error("Plage de lecture invalide")
    if args.from_step:
        print(
            f"Calcul des {args.from_step} premières décisions depuis l’allumage de la console…",
            flush=True,
        )
    buf = np.empty((224, 256), np.uint16)

    def show(frame, g, mask):
        if not g.bridge.screen(buf.ctypes.data):
            raise RuntimeError("Rendu indisponible")
        viewer.stdin.write(buf.data)

    cmd = video_command(args.speed)
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as viewer:
            res = play(
                skills,
                meta,
                seed=args.seed,
                limit=args.limit,
                render=2,
                each_frame=show,
                show_after=args.from_step,
                extra=args.extra,
                menu_frame=show if args.boot else None,
            )
            viewer.stdin.close()
            if viewer.wait():
                raise RuntimeError("Erreur du lecteur ffplay")
        print(json.dumps(compact(res)))
    except (BrokenPipeError, KeyboardInterrupt):
        print("Lecture interrompue.")


if __name__ == "__main__":
    main()
