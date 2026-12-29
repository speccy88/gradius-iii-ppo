"""Training-only visual reward. No command or desired route is provided."""

import numpy as np

# RGB565 classes calibrated from the visible colors of the metal and bonus walls.
colors = np.arange(65536, dtype=np.int32)
red = (colors >> 11) * 2
green = (colors >> 5) & 63
blue = (colors & 31) * 2
metal = (blue > red + 6) & (blue > green + 3) & (blue >= 10)
stone = (green >= 9) & (green >= red + 6) & (np.abs(green - blue) <= 5)
# The fortress also has a cobalt background. Only its silver-blue panels
# have a non-negligible, nearly balanced red and green component.
panel = (red >= 7) & (blue >= green + 5) & (np.abs(green - red) <= 10)
masks = {4: metal, 8: panel, 14: stone}
scenes = {4: 20, 8: 36, 14: 104}
rows = np.arange(12, 208, 3)
dist = np.arange(6, 93, 4)
discount = np.linspace(1.0, 0.28, len(dist), dtype=np.float32)
reach = np.arange(5, 172, 4)


def opening_distance(image, x, y, mask=stone):
    """Distance in pixels to a passable band at the next dense wall."""
    xs = np.minimum(255, x + reach)
    walls = mask[image[rows[:, None], xs[None, :]]]
    accumulated = np.cumsum(walls, axis=0, dtype=np.float32)
    dense = np.minimum(1.0, (accumulated[5:] - accumulated[:-5]) * 0.45)
    solid = dense.mean(axis=0)
    if not np.any(solid > 0.26):
        return 0.0
    # Prefer nearer obstructions. Several sampled columns reduce tile seams.
    center = int(np.argmax(solid - reach / 385.0))
    cost = dense[:, max(0, center - 2) : center + 3].mean(axis=1)
    heights = rows[3:-2][cost < 0.18]
    if not len(heights):
        return 0.0
    return float(np.min(np.abs(heights - y)))


def corridor_score(image, stage, x, y):
    """Score clearance using visible pixels in front of the ship, including diagonal openings."""
    if stage not in masks or not 0 <= x < 256 or not 0 <= y < 224:
        return 0.0
    xs = np.minimum(x + dist, 255)
    area = masks[stage][image[rows[:, None], xs[None, :]]]
    # Smooth the mask across five rows to attenuate stars and projectiles.
    c = np.cumsum(area, dtype=np.float32, axis=0)
    occupancy = np.minimum(1.0, (c[5:] - c[:-5]) * 0.39)
    # Steep slopes are visible but can be negotiated by changing altitude.
    occlusion = (occupancy @ discount) / discount.sum()
    displacement = np.abs(rows[3:-2] - y)
    near = occlusion[displacement.argmin()]
    open_cost = (occlusion + displacement / 110.0).min()
    base = float(0.31 * near + 0.69 * open_cost)
    if stage in (8, 14):
        distance = opening_distance(image, x, y, masks[stage])
        return -(0.27 * base + 0.73 * min(1.0, distance / 148.0))
    return -base


def vision_reward(g):
    r = g.r
    if r[0x70] != 6 or scenes.get(r[0x86]) != r[0x96]:
        return 0.0
    if not hasattr(g, "_sensor_rgb"):
        g._sensor_rgb = np.empty((224, 256), np.uint16)
    if not g.bridge.screen(g._sensor_rgb.ctypes.data):
        raise RuntimeError("Terrain sensing requires a rendered frame")
    return corridor_score(g._sensor_rgb, r[0x86], r[0x20A], r[0x20E] - 15)
