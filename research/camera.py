"""Measure the historical observation tensor on the button fixture.
The original game environment performs every preprocessing operation.
This diagnostic requires Gymnasium in addition to the basic install.
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "supplied/gradius-rl"))
from gradius_gym import GradiusEnv


def main(path):
    env = GradiusEnv()
    try:
        env.reset()
        for direction, count in [(8, 10), (7, 15), (0, 259)]:
            for _ in range(count):
                stack, reward, done, truncated, info = env.step([direction, 1, 0, 1])
                assert not (done or truncated)
        assert stack.shape == (4, 84, 84)
        changes = np.count_nonzero(stack[1:] != stack[:-1], axis=(1, 2))
        data = dict(shape=stack.shape, raw_shape=env._last_frame_rgb.shape,
                    changed=changes.tolist(), stack=stack.tolist())
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
        print(stack.shape, env._last_frame_rgb.shape, changes)
    finally:
        env.close()


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "tmp/camera.json"))
