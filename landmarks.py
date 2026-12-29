"""Learn transition tests on screen pixels from PPO's own successful episodes.

Input to the switch is one 8x8 tile of the current frame. Neither the duration
of a segment nor the number of rendered frames is used to switch actors.
"""

import hashlib
import json
import numpy as np
from game import observe, died, game_over
from actor import predict, pick, pad, info

# Integer RGB565 brightness. Integer tile sums avoid host-dependent rounding.
pixels = np.arange(65536, dtype=np.uint32)
LIGHT = (((pixels >> 11) * 2) + ((pixels >> 5) & 63) + (pixels & 31) * 2).astype(
    np.uint8
)
SIZE = 8
COLS, ROWS = 256 // SIZE, 224 // SIZE


def screen(g):
    if not hasattr(g, "_visible_frame"):
        g._visible_frame = np.empty((224, 256), np.uint16)
    image = g._visible_frame
    if not g.bridge.screen(image.ctypes.data):
        raise ValueError("Snes9x must render the current frame before recognition")
    return image


def features(image):
    return (
        LIGHT[image]
        .reshape(ROWS, SIZE, COLS, SIZE)
        .sum(axis=(1, 3), dtype=np.int32)
        .reshape(-1)
    )


def crossed(image, gate):
    tile, direction, twice_threshold = gate
    y, x = divmod(int(tile), COLS)
    region = image[y * SIZE : (y + 1) * SIZE, x * SIZE : (x + 1) * SIZE]
    brightness = int(LIGHT[region].sum())
    return int(direction) * (2 * brightness - int(twice_threshold)) > 0


class Contrast:
    """Choose a signed one-feature classifier with the largest separating gap."""

    def __init__(self):
        self.lower = self.upper = None

    def add(self, sample):
        if self.lower is None:
            self.lower = sample.copy()
            self.upper = sample.copy()
            return None
        up = sample - self.upper
        down = self.lower - sample
        pos, neg = int(up.argmax()), int(down.argmax())
        if up[pos] >= down[neg]:
            index, direction, gap, edge = pos, 1, int(up[pos]), self.upper[pos]
        else:
            index, direction, gap, edge = neg, -1, int(down[neg]), self.lower[neg]
        threshold = int(edge) + int(sample[index])
        np.minimum(self.lower, sample, out=self.lower)
        np.maximum(self.upper, sample, out=self.upper)
        if gap <= 0:
            return None
        return (index, direction, threshold), gap


def first_contact(g, callback=None):
    """Return control on the first visible target. Wait only on the empty opening screen."""
    waited = 0
    while not observe(g)[32]:
        if waited >= 480 or died(g.r):
            raise ValueError("No first wave detected")
        g.run(0, 1, 2 if callback else 1)
        waited += 1
        if callback:
            callback(waited, g)
    return waited


def prepare_visual(g, dr, anchor):
    if (dr / "parent.json").exists():
        meta = json.loads((dr / "parent.json").read_text())
        if meta.get("start") != "visible-target":
            raise ValueError("Cannot change the starting rule on an existing run")
        return
    if anchor.exists() or (dr / "progress.json").exists():
        raise ValueError("Use a fresh visual training run")
    delayed = first_contact(g)
    state = g.save()
    meta = dict(
        start="visible-target",
        neutral_frames=delayed,
        anchor_sha256=hashlib.sha256(state).hexdigest(),
        ram_sha256=hashlib.sha256(g.mem).hexdigest(),
    )
    anchor.write_bytes(state)
    (dr / "parent.json").write_text(json.dumps(meta, indent=2))


def reactive(weights, g, prev, draw=None):
    # Training has projected the time columns to zero. Do the same explicitly
    # at inference, independently of the duration of the previous exercise.
    inputs = np.zeros(128, np.float32)
    inputs[:112] = observe(g, prev)
    return pad(pick(predict(weights, inputs), draw))


def fit(g, state, initial_pad, weights, target, horizon, main_route=False):
    """Re-render only the chosen actor, then fit its exit on a visible change.

    Prefer a nearby, high-contrast frame. In a completely blank intermission
    an actor stays active until something visible changes. No clock fallback.
    """
    if np.count_nonzero(weights[0][112:]):
        raise ValueError("Time inputs remain active")
    g.load(state)
    prev = initial_pad
    model = Contrast()
    selected = None
    best = -float("inf")
    span = max(1, min(3, (horizon - target) // 2))
    maximum = max(target + 1, horizon - 1)
    for t in range(1, max(horizon, 600) + 1):
        prev = reactive(weights, g, prev)
        g.run(prev, 4, 1)
        if (
            died(g.r)
            or game_over(g.r)
            or (main_route and g.r[0x70] == 16 and g.r[0x86] == 4)
        ):
            if t <= horizon:
                raise RuntimeError("Accepted policy diverged on rendered verification")
            break
        image = screen(g)
        decision = model.add(features(image))
        # The brief transition before the closing credits has a separate mode.
        if decision and g.r[0x70] != 14:
            gate, gap = decision
            # A gap of 256 is four brightness units per pixel, averaged over 64 pixels.
            rank = min(1.0, gap / 256.0) - 0.26 * abs(t - target)
            if rank > best:
                if not crossed(image, gate):
                    raise ValueError("Invalid learned visual classifier")
                best = rank
                selected = dict(
                    prefix=g.save(),
                    summary=info(g.r),
                    prev=prev,
                    length=t,
                    gate=gate,
                    gap=gap,
                    check_length=horizon,
                )
        if selected and (
            t >= min(maximum, target + span) or (t >= target and best >= 1.0)
        ):
            break
    return selected
