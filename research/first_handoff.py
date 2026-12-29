"""Run the opening until the visual cue actually changes the actor.
No command, game state, recorded video or duration is read from a trace.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workers import context  # Set single-threaded BLAS before importing NumPy.
import numpy as np

from game import Game, observe, ship, score
from actor import predict, pick, pad
from landmarks import first_contact, crossed, screen
from reperes import read_model


def main():
    actors = read_model(Path("output/models/reperes.npz"))
    game = Game()
    try:
        print("Neutral frames until first contact", first_contact(game))
        previous, index = 0, 0
        for step in range(1, 601):  # Only an upper bound to stop a failed example.
            actor, gate = actors[index]
            inputs = np.zeros(128, dtype=np.float32)
            inputs[:112] = observe(game, previous)
            logits = predict(actor, inputs)
            mask = pad(pick(logits))
            game.run(mask, 4, 1)
            passed = crossed(screen(game), gate)
            if step == 1 or passed or index > 0:
                print(f"Decision {step} | actor {index + 1} | mask {mask} | "
                      f"position {ship(game.r)} | score {score(game.r)} | change {passed}")
            if index > 0:
                return
            previous = mask
            if passed:
                index += 1
        raise RuntimeError("No handoff observed. Check the core and model versions.")
    finally:
        game.close()


if __name__ == "__main__":
    main()
