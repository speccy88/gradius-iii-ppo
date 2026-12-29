"Gradius III figures. All inputs are local. Coordinates are in points from the upper left."

from pathlib import Path
import os
from reportlab.lib.utils import ImageReader
from math import hypot, pi, sin, cos
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import json

if __name__ == "__main__":
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1798502400")

root = Path(__file__).resolve().parent
assert (root / "language").read_text().strip() == "en"


def titres_figures():
    "Use the page bookmarks as figure titles."
    dico = {}
    for ligne in (root / "main.tex").read_text(encoding="utf-8").splitlines():
        if ligne.startswith(r"\hypertarget{jump"):
            texte = ligne.replace(r"\oe{}", "œ").replace("'", "’")
            if r"\pdfbookmark[1]" in texte:
                titre = texte.split(r"\pdfbookmark[1]{")[1].split("}")[0]
            else:
                titre = texte.rsplit("{", 1)[-1].rstrip("}")
        elif ligne.startswith(r"\drawfig{"):
            identifiant = ligne.split("{", 1)[1].split("}", 1)[0]
            dico[identifiant] = titre
    return dico


titres = titres_figures()


def n(x):
    return f"{x:,}".replace("-", "−")


def num(val, k=1):
    return f"{val:,.{k}f}".replace("-", "−")


def pct(val, k=1):
    return num(val, k) + "%"


def tm(step):
    s = int((compl["images"]["boot"] + step * 4 - 1) / d["active_hz"])
    return f"{s//60:02d}:{s%60:02d}"


def cmd(mask):
    dirs = [
        "neutral",
        "up",
        "down",
        "left",
        "up-left",
        "down-left",
        "right",
        "up-right",
        "down-right",
    ]
    k = mask & 240
    return (
        dirs[[0, 16, 32, 64, 80, 96, 128, 144, 160].index(k)]
        + "   "
        + " + ".join(
            name for bit, name in ((1, "B"), (2, "Y"), (256, "A")) if mask & bit
        )
    )


d = json.loads((root / "study.json").read_text())
compl = json.loads((root / "complements.json").read_text(encoding="utf-8"))
cal = json.loads((root / "calibration.json").read_text())
out = root / "figures"
out.mkdir(exist_ok=True)
for name, wt in [("Med", 500), ("Bold", 800)]:
    fm.registerFont(TTFont(name, str(root / "fonts" / f"Nunito{wt}.ttf")))
ENCRE = "132D51"
S = "425975"
WL = "FFFFFF"
LINE = "D6E4EF"
B = ("EAF6FF", "68ADFA", "104F9F", "237AD2")
G = ("E5FAF3", "46C6A2", "006655", "069B7D")
P = ("F3EEFF", "AE91FE", "6035A6", "8154CC")
ORANGE = ("FFF6DE", "EAB24B", "8F5000", "D8880D")
R = ("FFEEEB", "F59686", "AA3E36", "D35746")
pal = [B, P, ORANGE, G]


def col(x):
    return HexColor("#" + x)


W = 470


class Fig:
    def __init__(self, key, h):
        self.k, self.h = key, h
        self.c = Canvas(
            str(out / (key + ".pdf")),
            pagesize=(W, h),
            pageCompression=1,
            invariant=1,
            initialFontName="Med",
        )
        self.c.setTitle(titres[key])
        self.c.setSubject("Gradius III · PPO control · Technical report")
        self.c.setAuthor("Frédérick Blais")
        self.c.setLineJoin(1)
        self.c.setLineCap(1)

    def finish(self):
        self.c.showPage()
        self.c.save()

    def rect(self, x, y, w, h, fill=WL, stroke=None, r=5, lw=0.7, dash=None):
        a = self.c
        a.saveState()
        a.setLineWidth(lw)
        if stroke:
            a.setStrokeColor(col(stroke))
        if fill:
            a.setFillColor(col(fill))
        if dash:
            a.setDash(dash, 0)
        a.roundRect(x, self.h - y - h, w, h, r, fill=bool(fill), stroke=bool(stroke))
        a.restoreState()

    def text(self, x, y, s, size=10, color=ENCRE, bold=False, align="c", maxw=None):
        s = str(s)
        font = "Bold" if bold else "Med"
        # Guard against missing glyphs in font subsets.
        glyphes = fm.getFont(font).face.charWidths
        absents = {c for c in s if ord(c) not in glyphes}
        if absents:
            raise ValueError((self.k, "Missing glyphs", absents, s))
        width = fm.stringWidth(s, font, size)
        if maxw and width > maxw:
            size *= maxw / width
            if size < 8.2:
                print("SMALL", self.k, round(size, 1), s)
            width = maxw
        a = self.c
        a.setFillColor(col(color))
        a.setFont(font, size)
        left = x - (width / 2 if align == "c" else width if align == "r" else 0)
        if (
            left < -0.01
            or left + width > 470.1
            or y + size * 0.28 > self.h
            or y - size * 0.8 < 0
        ):
            print("EDGE", self.k, left, y, s)
        a.drawString(left, self.h - y, s)

    def line(self, x, y, u, v, color=S, w=1, dash=None):
        a = self.c
        a.saveState()
        a.setStrokeColor(col(color))
        a.setLineWidth(w)
        if dash:
            a.setDash(dash, 0)
        a.line(x, self.h - y, u, self.h - v)
        a.restoreState()

    def dot(self, x, y, r, color, edge=None, lw=0.6):
        a = self.c
        a.setFillColor(col(color))
        a.setLineWidth(lw)
        if edge:
            a.setStrokeColor(col(edge))
        a.circle(x, self.h - y, r, fill=1, stroke=bool(edge))

    def arrow(self, x, y, u, v, color=S, z=4.1):
        dx, dy = u - x, v - y
        length = hypot(dx, dy)
        dx *= z / length
        dy *= z / length
        self.line(x, y, u - 0.7 * dx, v - 0.7 * dy, color, 1.25)
        a = self.c
        p = a.beginPath()
        p.moveTo(u, self.h - v)
        p.lineTo(u - dx - 0.64 * dy, self.h - v + dy - 0.64 * dx)
        p.lineTo(u - dx + 0.64 * dy, self.h - v + dy + 0.64 * dx)
        p.close()
        a.setFillColor(col(color))
        a.drawPath(p, stroke=0, fill=1)

    def image(self, file, x, y, w, h, r=0, cols=1, rows=1, j=0):
        a = self.c
        a.saveState()
        p = a.beginPath()
        p.roundRect(x, self.h - y - h, w, h, r)
        a.clipPath(p, stroke=0, fill=0)
        a.drawImage(
            # Index by image content to avoid path-dependent PDF output.
            ImageReader(str(root / file)),
            x - w * (j % cols),
            self.h - y - h * (rows - j // cols),
            width=w * cols,
            height=h * rows,
            mask="auto",
        )
        a.restoreState()

    def icon(self, x, y, j, w=36):
        self.image("assets/icons.png", x - w / 2, y - w / 2, w, w, 0, 4, 3, j)

    def frame(self, x, y, j, w=150):
        self.image(f"shots/{j}.png", x, y, w, w * 7 / 8)

    def panel(self, x, y, w, h, tag, title, C=B):
        self.rect(x, y, w, h, C[0], C[1], 7, 0.75, [3, 2.5])
        self.rect(x + 8, y + 7, 16, 16, C[3], r=4)
        self.text(x + 16, y + 18.8, tag, 10.5, WL, True)
        self.text(x + 30, y + 19, title, 11, C[2], True, "l", w - 40)

    def pill(self, x, y, w, s, C=B, h=21, size=10):
        self.rect(x, y, w, h, C[0], r=5)
        self.text(
            x + w / 2, y + h * 0.5 + size * 0.34, s, size, C[2], True, maxw=w - 10
        )

    def row(self, y, items, h=89, x0=0, width=W):
        m = len(items)
        w = (width - 16 * (m - 1)) / m
        for j, (ico, title, a, b, C) in enumerate(items):
            x = x0 + j * (w + 16)
            self.rect(x + 0.6, y, w - 1.2, h, C[0], C[1], 6)
            self.icon(x + w / 2, y + 22, ico, 36)
            self.text(x + w / 2, y + 51, title, 11, C[2], True, maxw=w - 8)
            self.text(x + w / 2, y + 66, a, 9.5, ENCRE, False, maxw=w - 8)
            self.text(x + w / 2, y + 79, b, 9.5, ENCRE, False, maxw=w - 8)
            if j < m - 1:
                self.arrow(x + w + 2, y + h / 2, x + w + 14, y + h / 2, S)

    def metrics(self, y, items, h=49, x=0, w=W):
        z = (w - 6 * (len(items) - 1)) / len(items)
        for k, (measure, title, C) in enumerate(items):
            gauche = x + k * (z + 6)
            self.rect(gauche, y, z, h, C[0], r=5)
            self.text(
                gauche + z / 2, y + h * 0.37, title, 9.8, ENCRE, True, maxw=z - 10
            )
            self.text(
                gauche + z / 2, y + h * 0.76, measure, 13.4, C[2], True, maxw=z - 10
            )

    def table(self, y, head, rows, widths=None, dh=21, hi=None):
        widths = widths or [W / len(head)] * len(head)
        for j, row in enumerate([head] + list(rows)):
            top = y + j * dh
            C = (hi or {}).get(j, None)
            self.rect(
                0,
                top,
                W,
                dh - 1,
                (C[0] if C else ("E6F2FD" if j == 0 else "F2F6FB" if j % 2 else WL)),
                r=3,
            )
            x = 0
            for k, (v, w) in enumerate(zip(row, widths)):
                self.text(
                    x + (9 if k == 0 else w / 2),
                    top + dh * 0.5 + 3.6,
                    v,
                    10.4,
                    (C[2] if C else (B[2] if j == 0 else ENCRE)),
                    bool(j == 0 or C or k == 0),
                    "l" if k == 0 else "c",
                    w - (14 if k == 0 else 8),
                )
                x += w

    def bars(
        self, y, labels, nums, colors, top, ticks, x=124, w=286, dh=19, values=None
    ):
        h = len(nums) * dh
        for v in ticks:
            a = x + w * v / top
            self.line(a, y, a, y + h, LINE, 0.75)
            self.text(a, y + h + 11, n(v), 8.8, S)
        for i, (label, num, C) in enumerate(zip(labels, nums, colors)):
            b = y + dh * (i + 0.5)
            self.text(x - 8, b + 3.4, label, 10.3, C[2], True, "r", x - 10)
            end = x + w * num / top
            if num:
                self.rect(x, b - dh * 0.27, end - x, dh * 0.54, C[3], r=1.5)
            valeur = str(values[i] if values else n(num))
            # Keep grid lines clear of digits.
            largeur = min(fm.stringWidth(valeur, "Bold", 10), W - end - 5)
            hauteur = min(12, dh - 0.5)
            self.rect(
                end + 3,
                b - hauteur / 2,
                min(largeur + 4, W - end - 3),
                hauteur,
                WL,
                r=0,
            )
            self.text(
                end + 5,
                b + 3.3,
                valeur,
                10,
                ENCRE,
                True,
                "l",
                W - end - 5,
            )
        self.line(x, y, x, y + h, S, 0.6)

    def art(self, y, k):
        self.image(f"assets/{k}.jpg", 0, y, W, W / 3, 6)

    def strip(self, y, k):
        self.image("assets/landscapes.jpg", 0, y, W, W / 4.5, 5, 1, 3, k)

    def section(self, y, title, C=B, suffix=None):
        espace = W - 2 - (fm.stringWidth(suffix, "Med", 9.5) + 9 if suffix else 0)
        self.text(1, y, title, 11, C[2], True, "l", espace)
        if suffix:
            self.text(W - 1, y, suffix, 9.5, S, False, "r")

    def labelart(self, y, right=False):
        text = "AI illustration"
        x = 373 if right else 8
        self.rect(x, y, 89, 15, "142841", r=4)
        self.text(x + 44.5, y + 10.4, text, 8.6, WL, True)


# Figure 1 — flight-plan
f = Fig("flight-plan", 322)
f.art(0, "horizon")
f.labelart(133)
f.row(
    164,
    [
        (
            2,
            "Snes9x",
            "Game memory",
            "and frames",
            B,
        ),
        (
            3,
            "Actor network",
            "112 inputs",
            "2 hidden layers",
            P,
        ),
        (
            1,
            "Gamepad",
            "Buttons held",
            "for 4 frames",
            ORANGE,
        ),
        (
            7,
            "Brightness test",
            "Keep or switch",
            "the active actor",
            G,
        ),
    ],
)
f.table(
    261,
    ["Stages cleared", "Score (points)", "Lives lost", "Actors used"],
    [["10 of 10", n(d["runs"][-1][0]), str(d["runs"][-1][1]), n(d["runs"][-1][4])]],
    [132, 113, 105, 120],
    dh=29,
    hi={1: G},
)
f.finish()

# Figure 2 — first-encounter
f = Fig("first-encounter", 226)
f.frame(0, 1, 1170, 256)
for j, (ico, title, sub, C) in enumerate(
    [
        (
            0,
            "Ship position",
            "The ship is on the left.",
            B,
        ),
        (
            5,
            "Power meter",
            "The meter runs along the bottom.",
            ORANGE,
        ),
        (
            1,
            "Buttons pressed",
            cmd(d["actions"]["1170"][-1][0]),
            P,
        ),
        (
            6,
            "Video position",
            "Video" + "  " + tm(1170) + "     /     " + "decision " + n(1170),
            G,
        ),
    ]
):
    y = 1 + j * 57
    f.rect(265, y, 205, 52, C[0], r=5)
    f.icon(290, y + 26, ico, 35)
    f.text(314, y + 20, title, 11, C[2], True, "l", 151)
    f.text(314, y + 36, sub, 9.4, ENCRE, False, "l", 151)
f.finish()


# Figure 3 — button-test
f = Fig("button-test", 221)
for j, (name, title, C) in enumerate(
    [
        ("ready", "Shared starting state", B),
        ("button-y", "After 8 frames with Y", ORANGE),
        ("button-a", "After 8 frames with A", G),
    ]
):
    x = 159 * j
    f.pill(x, 1, 152, title, C, 22, 10.5)
    f.frame(x, 29, name, 152)
    f.rect(x, 168, 152, 51, C[0])
    m = cal[name]
    f.text(
        x + 76,
        182,
        "Meter  " + str(m["meter"]) + "    /    " + "Weapon  " + str(m["weapon"]),
        10,
        C[2],
        True,
    )
    f.text(
        x + 76,
        198,
        [
            "Missile slot selected",
            "Selection unchanged",
            "Missiles equipped",
        ][j],
        10,
        ENCRE,
    )
    f.text(x + 76, 212, n(m["score"]) + " points", 9, S)
f.finish()

# Figure 5 — cnn
f = Fig("cnn", 218)
f.panel(
    0.5,
    1,
    469,
    132,
    "A",
    "Input and feature map dimensions after each convolution",
    B,
)
for j, (title, w, maps, kernel, step) in enumerate(
    [
        ("Input", 84, 4, None, None),
        ("Conv. 1", 20, 32, 8, 4),
        ("Conv. 2", 9, 64, 4, 2),
        ("Conv. 3", 7, 64, 3, 1),
    ]
):
    x = 58 + j * 117
    z = [39, 32, 26, 22][j]
    for b in range(3, -1, -1):
        f.rect(
            x - 4 - z * 0.5 + 3.2 * b,
            61 - z * 0.5 + 4 - 3 * b,
            z,
            z,
            [B, P, P, G][j][3] if b else WL,
            [B, P, P, G][j][1],
            2,
            0.8,
        )
    f.text(
        x,
        97,
        title + "    " + str(maps) + " × " + str(w) + " × " + str(w),
        9.7,
        ENCRE,
        True,
        maxw=106,
    )
    f.text(
        x,
        117,
        (
            "Successive frames"
            if not j
            else str(kernel) + " × " + str(kernel) + "    stride " + str(step)
        ),
        9.6,
        S,
    )
    if j < 3:
        f.arrow(x + 34, 61, x + 80, 61, B[3])
f.panel(
    0.5,
    141,
    469,
    76,
    "B",
    "Flattening and outputs of the shared dense layer",
    P,
)
for j, (x, libelle, dimension) in enumerate(
    [(12, "Flatten", n(3136)), (141, "Dense and ReLU", "512")]
):
    f.rect(x, 171, 106, 37, WL)
    f.text(x + 53, 185, libelle, 10.3, P[2], True)
    f.text(x + 53, 200, dimension, 10, ENCRE)
f.arrow(121, 189.5, 137, 189.5, P[3])
f.line(250, 189.5, 270, 189.5, P[3], 1.2)
f.line(270, 178, 270, 201, P[3], 1.2)
for y, nom, valeur in [(178, "Policy", "9 + 2 + 2 + 2"), (201, "Value", "1")]:
    f.arrow(270, y, 287, y, P[3])
    f.rect(291, y - 10, 167, 20, WL, r=4)
    f.text(303, y + 3.5, nom, 10.3, P[2], True, "l")
    f.text(413, y + 3.5, valeur, 10, ENCRE, True)
f.finish()

# Figure 6 — one-filter
f = Fig("one-filter", 188)
f.panel(
    0.5,
    1,
    469,
    186,
    "A",
    "Example filter measuring a horizontal intensity difference",
    P,
)
for k, (name, x, arr) in enumerate(
    [
        ("Intensities", 19, [[0, 1, 3], [0, 1, 3], [0, 1, 3]]),
        ("Filter weights", 146, [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]),
        ("Products", 273, [[0, 0, 3], [0, 0, 3], [0, 0, 3]]),
    ]
):
    f.text(x + 43, 44, name, 10.5, P[2], True)
    for r, row in enumerate(arr):
        for c, a in enumerate(row):
            f.rect(
                x + c * 29,
                53 + r * 29,
                26,
                26,
                (G[1] if a > 1 else B[0] if a == 1 else R[1] if a < 0 else WL),
                r=3,
            )
            f.text(x + c * 29 + 13, 70 + r * 29, n(a), 12, ENCRE, True)
    if k < 2:
        if k == 0:
            # Hadamard product symbol.
            f.dot(x + 105, 95, 5, WL, P[2], 1.1)
            f.dot(x + 105, 95, 1.5, P[2])
        else:
            f.text(x + 105, 101, "=", 18, P[2], True)
f.arrow(363, 95, 383, 95, P[3])
f.rect(389, 62, 64, 66, G[0], G[1])
f.text(421, 81, "Sum", 10.5, G[2], True)
f.text(421, 109, "9", 17, G[2], True)
f.text(
    234,
    166,
    "Swapping the columns reverses the sign. Rectification gives ReLU(−9) = 0.",
    11,
    ENCRE,
    True,
)
f.finish()

# Figure 7 — october
f = Fig("october", 264)
f.section(
    12,
    "October evaluation scores",
    B,
    "Points per game, up to 1,500 decisions",
)
f.bars(
    23,
    ["No action", "Random (mean)"]
    + ["Phase " + str(i) for i in (1, 2, 5, 6, 7, 8, 9, 10)],
    d["early"],
    [B, B, P, P, P, P, G, R, P, P],
    12000,
    [0, 3000, 6000, 9000, 12000],
    104,
    311,
    18.2,
    [("≈ " if i == 5 else "") + n(x) for i, x in enumerate(d["early"])],
)
f.pill(
    0,
    228,
    470,
    "Phase 7 ended at the time limit with 8 capsules collected, 2 activations and 2 lives lost.",
    G,
    33,
    10.2,
)
f.finish()

# Figure 8 — decimal
f = Fig("decimal", 190)
f.panel(
    0.5,
    1,
    469,
    107,
    "A",
    "Contribution of each byte to the decoded score",
    B,
)
for j, (pair, mult, desc) in enumerate(
    [
        ("00", "× 1", "units"),
        ("02", "× 100", "hundreds"),
        ("01", "× " + n(10000), "ten thousands"),
    ]
):
    x = 12 + j * 104
    f.rect(x, 32, 98, 64, WL)
    f.text(x + 49, 53, pair, 16, B[2], True)
    f.text(x + 49, 70, mult, 10.5, ENCRE, True)
    f.text(x + 49, 85, desc, 9, S, maxw=90)
    if j < 2:
        f.text(x + 101, 68, "+", 10, B[2], True)
f.arrow(324, 65, 350, 65, B[3])
f.text(404, 61, n(10200), 16, G[2], True)
f.text(404, 79, "points", 10, S)
f.metrics(
    118,
    [
        ("201 points", "Score with reversed bytes", R),
        (num((201 - 9900) / 100, 2), "Reward with reversal", R),
        ("+3", "Reward without reversal", G),
    ],
    68,
)
f.finish()

# Figure 9 — seventeen-attempts
f = Fig("seventeen-attempts", 226)
f.section(
    12,
    "October model selection index",
    P,
    "Deterministic score + five-game mean",
)
f.bars(
    26,
    [
        "Phase 7",
        "Mean weights 7 and 34*",
        "Anchored practice",
        "Mean weights 7, 9 and 10",
        "KL anchoring",
        "Combined predictions",
        "KL divergence limit",
        "Imitation",
        "Further PPO training",
    ],
    [19540, 19360, 18620, 18480, 17840, 17200, 17000, 16780, 13280],
    [G, P, ORANGE, P, P, P, P, B, R],
    20000,
    [0, 5000, 10000, 15000, 20000],
    125,
    295,
    20,
)
f.finish()

# Figure 10 — two-lessons
f = Fig("two-lessons", 202)
for j, (label, C, things) in enumerate(
    [
        (
            "Imitation learning",
            B,
            [
                (
                    8,
                    "Demonstration",
                    "Recorded trajectory",
                ),
                (
                    1,
                    "Label",
                    "Reference action",
                ),
                (
                    3,
                    "Training signal",
                    "Prediction error",
                ),
            ],
        ),
        (
            "Reinforcement learning",
            G,
            [
                (
                    3,
                    "Current policy",
                    "Sampled action",
                ),
                (
                    2,
                    "Snes9x",
                    "Next game state",
                ),
                (
                    10,
                    "Training signal",
                    "Transition reward",
                ),
            ],
        ),
    ]
):
    y = 1 + j * 104
    f.panel(0.5, y, 469, 96, chr(65 + j), label, C)
    for h, (ico, a, b) in enumerate(things):
        x = 9 + h * 156
        f.rect(x, y + 31, 139, 56, WL)
        f.icon(x + 19, y + 50, ico, 29)
        f.text(x + 87, y + 54, a, 10.1, C[2], True, maxw=102)
        f.text(x + 70, y + 78, b, 9.2, ENCRE, maxw=133)
        if h < 2:
            f.arrow(x + 141, y + 59, x + 154, y + 59, C[3])
f.finish()


# Figure 11 — snes9x-loop
f = Fig("snes9x-loop", 219)
f.row(
    1,
    [
        (
            3,
            "A   Actor (Python)",
            "Compute action",
            "from state",
            P,
        ),
        (
            4,
            "C++ bridge",
            "ctypes",
            "Button state",
            B,
        ),
        (
            2,
            "Snes9x core",
            "retro_run()",
            "4 calls",
            ORANGE,
        ),
        (
            8,
            "Next state",
            "Game memory",
            "and pixels",
            G,
        ),
    ],
)
f.line(417, 92, 417, 109, G[3], 1.1)
f.line(417, 109, 54, 109, G[3], 1.1)
f.arrow(54, 109, 54, 92, G[3])
f.rect(124, 97, 222, 23, WL)
f.text(
    235,
    112,
    "Build the next observation",
    10,
    G[2],
    True,
)
f.panel(
    0.5,
    127,
    469,
    90,
    "B",
    "Startup sequence and transfer to neural control",
    B,
)
for j, (x, w, libelle, v, C) in enumerate(
    [
        (
            10,
            134,
            "Default menus",
            n(4000) + " frames",
            B,
        ),
        (
            164,
            140,
            "Wait for a target",
            "341 idle frames",
            ORANGE,
        ),
        (
            324,
            136,
            "Gameplay",
            n(37916) + " actions",
            G,
        ),
    ]
):
    f.rect(x, 158, w, 49, WL)
    f.text(x + w / 2, 177, libelle, 10.4, C[2], True, maxw=w - 10)
    f.text(x + w / 2, 193, v, 9.7, ENCRE)
    if j != 2:
        f.arrow(x + w + 3, 183, x + w + 16, 183)
f.finish()

# Figure 12 — four-frames
f = Fig("four-frames", 226)
f.section(
    12,
    "A   Bitmask passed to the emulator",
    B,
    "First actor decision",
)
bits = [("B", 1), ("Y", 2), ("Up", 16), ("Left", 64)]
for i, (key, mask) in enumerate(bits):
    f.pill(i * 82, 24, 68, key + "   " + str(mask), B, 25, 11)
    if i < 3:
        f.text(i * 82 + 75, 40, "+", 11, ENCRE, True)
f.arrow(328, 36, 359, 36, B[3])
f.pill(369, 24, 100, "Mask  83", P, 25, 11)
for i in range(4):
    x = i * 119
    f.rect(x, 59, 113, 63, G[0] if i == 3 else "F1F5F9")
    f.text(
        x + 56,
        76,
        "Frame " + str(i + 1),
        10.8,
        G[2] if i == 3 else ENCRE,
        True,
    )
    f.text(x + 56, 93, "retro_run()", 9.7, S)
    f.text(
        x + 56,
        110,
        "Read pixels" if i == 3 else "Emulate",
        10,
        G[2] if i == 3 else S,
        True,
    )
f.panel(
    0.5,
    131,
    469,
    93,
    "B",
    "Bit allocation in a 16-bit RGB565 pixel",
    B,
)
for i, (start, bits, C, ch) in enumerate(
    [
        (0, 5, R, "Red"),
        (5, 6, G, "Green"),
        (11, 5, B, "Blue"),
    ]
):
    x = 16 + start * 27.5
    for k in range(bits):
        f.rect(x + k * 27.5, 166, 24, 19, C[3], r=3)
        f.text(x + k * 27.5 + 12, 179, 15 - start - k, 9.2, WL, True)
    f.text(x + 13.75 * bits, 206, ch + "    " + str(bits) + " bits", 10.2, C[2], True)
f.finish()

# Figure 13 — observation
f = Fig("observation", 236)
f.section(12, "Input variables by group", B, "112 variables per observation")
# The caption also identifies the eight context variables.
for j, (q, nom, teinte) in enumerate(
    [
        (16, "Ship", B),
        (8, "Context", ORANGE),
        (40, "Objects", P),
        (48, "Hazard maps", G),
    ]
):
    x = [0, 107, 208, 315][j]
    largeur = [102, 96, 102, 155][j]
    f.pill(x, 22, largeur, nom + "  (" + str(q) + ")", teinte, 27, 10.5)
f.panel(0.5, 59, 222, 175, "A", "Variables describing each object", P)
for k, (lab, a) in enumerate(
    [
        ("Presence flag", 1),
        ("Position offsets", 2),
        ("Short-range offsets", 2),
        ("Velocity components", 2),
        ("Proximity measure", 1),
    ]
):
    f.rect(10, 91 + k * 28, 203, 23, WL)
    f.text(18, 106 + k * 28, lab, 10, ENCRE, False, "l")
    f.text(197, 106 + k * 28, a, 11.3, P[2], True)
f.panel(231, 59, 238.5, 175, "B", "Hazard distribution", G)
f.text(261, 92, "by direction and distance range", 10.4, G[2], True, "l", 201)
# Illustrative points. Radii show bins on a nonlinear scale.
cx, cy = 302, 164
for a in (57, 39, 18):
    f.dot(cx, cy, a, WL, G[1])
for k in range(8):
    theta = pi / 8 + pi * k / 4
    f.line(cx, cy, cx + 57 * cos(theta), cy + 57 * sin(theta), G[1], 0.7)
for x, y in [(47, 0), (24, -23), (-14, 0), (-34, 35)]:
    f.dot(cx + x, cy + y, 2.9, R[3])
f.icon(cx, cy, 0, 19)
for j, t in enumerate(
    ["Example map", "d < 28", "28 ≤ d < 62", "d ≥ 62", "d in game units"]
):
    f.text(414, 121 + 23 * j, t, 9.8, G[2] if not j else ENCRE, not j, maxw=94)
f.finish()

# Figure 14 — actor
f = Fig("actor", 239)
f.section(
    12,
    "Actor computation at decision 1",
    P,
    "Reference run",
)
for j, (title, desc, C) in enumerate(
    [
        ("112", "Inputs", B),
        ("64", "tanh", P),
        ("64", "tanh", P),
        ("15", "Logits", G),
    ]
):
    x = j * 122
    f.rect(x, 22, 104, 46, C[0])
    f.text(x + 52, 39, desc, 10, ENCRE, True)
    f.text(x + 52, 58, title, 13.5, C[2], True)
    if j < 3:
        f.arrow(x + 106, 45, x + 120, 45)
p = d["neural"]["1"]["probabilities"]
f.panel(0.5, 78, 252, 159, "A", "Probability by direction", P)
for i, (x, y) in enumerate(
    [(1, 1), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1), (0, 0)]
):
    left = 10 + 81 * x
    top = 109 + 40 * y
    f.rect(left, top, 72, 36, P[3] if i == 8 else WL)
    f.text(
        left + 36,
        top + 14,
        [
            "Neutral",
            "Up",
            "Up-right",
            "Right",
            "Down-right",
            "Down",
            "Down-left",
            "Left",
            "Up-left",
        ][i],
        9.5,
        WL if i == 8 else S,
        True,
        maxw=68,
    )
    f.text(left + 36, top + 29, pct(p[0][i]), 10.7, WL if i == 8 else ENCRE, True)
f.panel(261, 78, 208.5, 159, "B", "Button probabilities", B)
for i, key in enumerate(["B", "Y", "A"]):
    val = p[i + 1][1]
    y = 120 + i * 33
    f.text(283, y + 4, key, 11, B[2], True)
    f.rect(298, y - 5, 104, 10, WL, r=3)
    f.rect(298, y - 5, 104 * val / 100, 10, G[3] if val > 50 else ORANGE[3], r=3)
    f.text(456, y + 4, pct(val), 10.3, ENCRE, True, "r")
f.text(
    365,
    218,
    "B and Y pressed, A released",
    10.3,
    B[2],
    True,
)
f.finish()

# Figure 15 — advantage
f = Fig("advantage", 195)
f.panel(
    0.5,
    1,
    469,
    116,
    "A",
    "Estimated values and rewards in a hypothetical episode",
    P,
)
for j, (ico, libelle, s, C) in enumerate(
    [
        (3, "Initial state", "V = 2", P),
        (0, "Next state", "V = 3", B),
        (10, "Terminal state", "V = 0", G),
    ]
):
    x = 11 + j * 167
    f.rect(x, 32, 112, 75, WL)
    f.icon(x + 56, 52, ico, 32)
    f.text(x + 56, 83, libelle, 10.4, C[2], True)
    f.text(x + 56, 98, s, 10.4, ENCRE)
    if j < 2:
        f.text(x + 139, 60, ["r = 1", "r = 4"][j], 10.2, ENCRE, True)
        f.arrow(x + 117, 70, x + 161, 70, C[3])
f.metrics(
    126,
    [
        (num(1 + 0.997 * 3 - 2, 3), "First error", B),
        ("+1", "Last error", P),
        (
            num(1 + 0.997 * 3 - 2 + 0.997 * 0.965, 3),
            "First advantage",
            G,
        ),
        (
            num(1 + 0.997 * 3 + 0.997 * 0.965, 3),
            "Critic target",
            G,
        ),
    ],
    67,
)
f.finish()

# Figure 16 — ppo
f = Fig("ppo", 219)
f.section(
    12,
    "Contribution to the PPO objective",
    P,
    "Fixed advantages of +1 and −1",
)


def xy(x, y):
    return 47 + (x - 0.4) * 330, 97 - y * 45


f.text(5, 31, "L(q, A)", 9.6, ENCRE, True, "l")
for x in [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]:
    a, _ = xy(x, 0)
    f.line(
        a,
        23,
        a,
        171,
        ORANGE[3] if x in [0.8, 1.2] else LINE,
        0.8,
        [3, 2] if x in [0.8, 1.2] else None,
    )
    f.text(a, 185, num(x), 9.6, S)
for y in [-1, 0, 1]:
    _, b = xy(1, y)
    f.line(47, b, 443, b, S if not y else LINE, 0.7)
    f.text(36, b + 3.5, n(y), 10, S, True, "r")
for start, end, fun, C in [
    (0.4, 1.2, lambda x: x, G),
    (1.2, 1.6, lambda x: 1.2, G),
    (0.4, 0.8, lambda x: -0.8, R),
    (0.8, 1.6, lambda x: -x, R),
]:
    f.line(*xy(start, fun(start)), *xy(end, fun(end)), C[3], 2.8)
f.dot(*xy(1.5, 1.2), 3.8, G[3], WL)
f.dot(*xy(0.8, -0.8), 3.8, R[3], WL)
f.text(408, 57, "Plateau at 1.2", 9.6, G[2], True)
f.text(107, 161, "Plateau at −0.8", 9.6, R[2], True)
f.text(107, 39, "A = +1", 10, G[2], True)
f.text(402, 124, "A = −1", 10, R[2], True)
f.text(
    235,
    208,
    "Ratio q of current action probability to probability at collection",
    10.5,
    ENCRE,
    True,
)
f.finish()


# Figure 17 — reward
f = Fig("reward", 206)
f.panel(
    0.5,
    1,
    469,
    121,
    "A",
    "Reward for a 300-point increase and one capsule",
    G,
)
for j, (v, libelle, C) in enumerate(
    [
        ("3", "Score gain ÷ 100", B),
        ("4", "Meter advance", G),
        (num(0.03, 2), "Per-decision bonus", ORANGE),
        (num(7.03, 2), "Subtotal", P),
    ]
):
    x = 11 + j * 116
    f.rect(x, 32, 100, 46, WL)
    f.text(x + 50, 52, v, 13, C[2], True)
    f.text(x + 50, 69, libelle, 9.5, ENCRE)
    if j < 3:
        f.text(x + 108, 59, "=" if j == 2 else "+", 11, ENCRE, True)
f.text(
    235,
    104,
    num(0.35, 2) + " + " + num(0.20, 2) + " × " + num(7.03, 2) + " = " + num(1.756, 3),
    12,
    G[2],
    True,
)
f.metrics(
    132,
    [
        ("−6", "Failure before adjustment", R),
        ("+3", "Survival at exercise end", G),
        (
            "× " + num(0.29, 2),
            "Wall coefficient",
            ORANGE,
        ),
    ],
    71,
)
f.finish()

# Figure 18 — general
f = Fig("general", 238)
f.section(
    12,
    "A   General model scores",
    B,
    "Limit of 1,500 decisions per game",
)
lab = [
    "0.81 M",
    "1.44 M",
    "2.94 M",
    "4.03 M",
]
f.table(
    20,
    [
        "Training decisions",
        "Deterministic score",
        "Five-game mean",
    ],
    [[s, n(a), n(b)] for s, (a, b) in zip(lab, d["general"])],
    [145, 167, 158],
    19.6,
    {4: G},
)
f.section(
    139,
    "B   Mean score after masking",
    P,
    "25 games per condition",
)
f.bars(
    148,
    [
        "All inputs",
        "Objects masked",
        "Time masked",
    ],
    d["ablation"][-1],
    [G, R, P],
    12000,
    [0, 3000, 6000, 9000, 12000],
    117,
    293,
    23,
)
f.finish()

# Figure 19 — guard
f = Fig("guard", 219)
f.panel(
    0.5,
    1,
    469,
    126,
    "A",
    "Segment length and test margin from a saved state",
    B,
)
f.icon(33, 62, 9, 40)
f.arrow(56, 62, 70, 62)
f.rect(75, 45, 230, 36, P[3])
f.rect(308, 45, 144, 36, ORANGE[3])
f.text(190, 66, "Target segment of 45 decisions", 11, WL, True)
f.text(380, 66, "28 extra decisions", 10.5, WL, True)
f.line(306, 35, 306, 111, ENCRE, 1, [2, 3])
f.text(185, 102, "Proposed switch", 10.3, ENCRE, True)
f.arrow(242, 99, 300, 99)
f.text(380, 103, "Survival test", 10, ORANGE[2], True)
for j, (libelle, r, C) in enumerate(
    [
        (
            "Collision in test margin",
            "Reject candidate",
            R,
        ),
        (
            "Survival for 73 decisions",
            "Rank and fit threshold",
            G,
        ),
    ]
):
    y = 136 + j * 43
    f.rect(0, y, W, 36, C[0])
    f.icon(22, y + 18, 6 if not j else 11, 29)
    f.text(46, y + 22, libelle, 10.5, C[2], True, "l")
    f.arrow(220, y + 18, 250, y + 18, C[3])
    f.text(264, y + 22, r, 10.5, C[2], True, "l")
f.finish()

# Figure 20 — three-routes
f = Fig("three-routes", 197)
f.table(
    1,
    [
        "A    Controller",
        "Actors",
        "Decisions",
        "Score",
        "Lives lost",
    ],
    [
        [s, n(r[4]), n(r[3]), n(r[0]), str(r[1])]
        for s, r in zip(
            ["Timed", "Timed variant", "Visual switches"],
            d["runs"],
        )
    ],
    [131, 71, 89, 89, 90],
    24,
    {3: G},
)
f.panel(
    0.5,
    105,
    469,
    90,
    "B",
    "Equal weighted distances in exact arithmetic",
    ORANGE,
)
for j, (x, y) in enumerate([(79, 6), (27, 86)]):
    f.rect(10 + 230 * j, 136, 219, 47, WL)
    f.text(119 + 230 * j, 154, "Target " + str(j + 1), 10.6, ORANGE[2], True)
    f.text(
        119 + 230 * j, 173, f"{x} + {num(.65,2)} × {y} = {num(82.9)}", 11.3, ENCRE, True
    )
f.finish()

# Figure 21 — cue-rule
f = Fig("cue-rule", 217)
f.row(
    1,
    [
        (
            2,
            "A   Snes9x frame",
            "256 × 224 pixels",
            "in RGB565 format",
            B,
        ),
        (
            7,
            "896 tiles",
            "Sum intensities",
            "over 8 × 8 pixels",
            B,
        ),
        (
            6,
            "Contrast",
            "Gap from prior",
            "extremes",
            ORANGE,
        ),
        (
            9,
            "Selected test",
            "Tile, direction",
            "and threshold",
            G,
        ),
    ],
)
f.panel(
    0.5,
    99,
    469,
    116,
    "B",
    "Test on the selected tile after each decision",
    P,
)
f.rect(13, 133, 144, 64, WL)
f.icon(42, 165, 7, 41)
f.text(108, 159, "Sum over", 10.3, P[2], True)
f.text(108, 174, "64 pixels", 10.3, P[2], True)
for j, (decision, effect, C) in enumerate(
    [
        ("Threshold not crossed", "Same actor", B),
        ("Threshold crossed", "Next actor", G),
    ]
):
    y = 135 + j * 40
    f.arrow(159, 165, 200, y + 13, C[3])
    f.pill(205, y, 111, decision, C, 26)
    f.arrow(319, y + 13, 338, y + 13, C[3])
    f.pill(343, y, 114, effect, C, 26)
f.finish()

# Figure 22 — flash
f = Fig("flash", 266)
gate = d["gate"]
actif = gate["index"] + 1
decision = gate["step"]
for i, j in enumerate((decision - 1, decision, decision + 1)):
    x = 159 * i
    f.frame(x, 23, j, 152)
    if i < 2:
        f.rect(
            x + (gate["tile"] % 32) * 8 * 152 / 256 - 1,
            23 + (gate["tile"] // 32) * 8 * 152 / 256 - 1,
            8 * 152 / 256 + 2,
            8 * 152 / 256 + 2,
            None,
            "45FFC6",
            0.3,
            1.35,
        )
        f.arrow(x + 45, 23 + 98, x + 26, 23 + 82, "45FFC6")
    f.text(
        x + 76,
        13,
        "Actor " + str(actif + (i == 2)) + " · Decision " + n(j),
        9.8,
        P[2] if i < 2 else G[2],
        True,
        maxw=151,
    )
    mask, xx, yy, score, bright = d["actions"][str(j)][-1]
    f.pill(x, 161, 152, cmd(mask), P if i < 2 else G, 21)
f.section(
    199,
    "Tile intensity sum for actor 319",
    P,
    "Theoretical maximum of 11,968",
)
valeurs = [
    d["brightness"][-2],
    gate["previous_extreme"],
    gate["twice_threshold"] / 2,
    gate["boundary"],
]
for k, (val, nom, teinte) in enumerate(
    zip(
        valeurs,
        ["Before switch", "Prior maximum", "Fitted threshold", "Threshold crossed"],
        [B, B, ORANGE, G],
    )
):
    x = k * 119
    f.rect(x, 207, 113, 57, teinte[0], r=5)
    f.text(x + 56.5, 221, nom, 9.6, ENCRE, True, maxw=105)
    f.text(x + 56.5, 240, num(val, 1 if k == 2 else 0), 12.8, teinte[2], True)
    f.text(x + 56.5, 256, pct(100 * val / (64 * (2 * 31 + 63 + 2 * 31))), 10, S)
f.finish()

ap = json.loads((root / "appendix.json").read_text())
stages = d["stages"]
# Figure 23 — practice
f = Fig("practice", 259)
f.section(
    12,
    "Retries by stage at the start of the attempt",
    B,
    "386 recorded retries",
)
f.bars(
    23,
    ["Stage " + str(k + 1) for k in range(10)],
    [r["retries"] for r in d["stages"]],
    [R if j == 6 else ORANGE if j in (2, 7, 8) else B for j in range(10)],
    160,
    [0, 40, 80, 120, 160],
    70,
    355,
    16.2,
)
f.metrics(
    208,
    [
        (n(sum(r["attempts"] for r in stages)), "Attempts started", B),
        (n(ap["journal_counts"]["accepted"]), "Accepted segments", P),
        (n(sum(r["discarded"] for r in stages)), "Removed segments", R),
        (n(sum(r["exits"] for r in stages)), "Retained segments", G),
    ],
    49,
)
f.finish()

# Figure 24 — bestiary
f = Fig("bestiary", 236)
f.image("assets/foes.jpg", 0, 1, W, W * 793 / 1983, 6)
f.labelart(165, True)
for j, s in enumerate(
    ["Drones", "Stone heads", "Jointed vines", "Pincer cell"]
):
    x, y = 7 + j % 2 * W / 2, 8 + j // 2 * W * 793 / (2 * 1983)
    f.rect(x, y, 17, 17, pal[j][0], pal[j][2], 4, 0.55)
    f.text(x + 8.5, y + 12, chr(65 + j), 10.5, pal[j][2], True)
    f.pill(j * 119, 198, 113, chr(65 + j) + "    " + s, pal[j], 33, 10.5)
f.finish()


# Figures 25 to 34 — decision indices for the two frames in each stage.
pairs = [
    (861, 2120),
    (4180, 5320),
    (7870, 9700),
    (12000, 14330),
    (16840, 17330),
    (20350, 22050),
    (23437, 24020),
    (25350, 26830),
    (30403, 33430),
    (35500, 37200),
]
for k, (st, pair) in enumerate(zip(d["stages"], pairs), 1):
    f = Fig(f"stage-{k:02}", 353)
    f.art(0, f"boss{k:02}")
    f.labelart(133, True)
    for j, step in enumerate(pair):
        x = j * 290
        mask, xx, yy, score, bright = d["actions"][str(step)][-1]
        f.frame(x, 166, step, 180)
        f.pill(
            x,
            328,
            180,
            chr(65 + j) + "   " + tm(step) + "    " + cmd(mask),
            B if not j else P,
            23,
            9.6,
        )
    stats = [
        (n(st["gain"]), "Gain (points)", G),
        (n(st["exits"]), "Switches", P),
        (
            n(st["retries"]),
            "Retries",
            ORANGE,
        ),
        (n(st["backtracks"]), "Backtracks", B),
    ]
    for b, (stat, lab, C) in enumerate(stats):
        y = 166 + 47.5 * b
        f.rect(187, y, 96, 42, C[0])
        f.text(235, y + 15.5, lab, 9.4, ENCRE, True, maxw=90)
        f.text(235, y + 32.5, stat, 12.2, C[2], True)
    f.finish()

# Figure 35 — proof
f = Fig("proof", 220)
for k, (shot, name) in enumerate(
    [
        (37916, "Last action"),
        ("after-2600", "Credits"),
        ("after-6750", "Next loop announced"),
    ]
):
    x = k * 159
    f.frame(x, 1, shot, 152)
    f.pill(x, 139, 152, name, [B, P, G][k], 22)
images = compl["images"]
f.metrics(
    169,
    [
        (n(images["start"]) + " frames", "Menus", B),
        (n(images["cue_wait"]) + " frames", "Wait for target", ORANGE),
        (n(images["frames"]) + " frames", "Neural control", P),
        (n(images["extra_passive_frames"]) + " frames", "Passive ending", G),
    ],
    49,
)
f.finish()

# Figure 36 — stress
f = Fig("stress", 220)
f.section(
    13,
    "First loops completed by condition",
    B,
    "23 trials per controller",
)
records = d["robustness"]
f.table(
    24,
    [
        "Test condition",
        "Timed",
        "Hybrid",
        "Trials per controller",
    ],
    [
        [label, str(r[2]), str(s[2]), str(r[3])]
        for r, s, label in zip(
            records[:5],
            records[5:],
            [
                "Reference start",
                "Menu timing shift",
                "Wait after menus",
                "Extended press",
                "Sampled actions",
            ],
        )
    ],
    [170, 82, 76, 142],
    23,
    {1: B, 3: G, 4: G},
)


def bilan_perturbe(lignes):
    return f"{sum(r[2] for r in lignes)} / {sum(r[3] for r in lignes)}"


f.metrics(
    170,
    [
        (bilan_perturbe(records[1:5]), "Timed, perturbed", R),
        (bilan_perturbe(records[6:10]), "Hybrid, perturbed", B),
        ("None", "Clears after divergence", ORANGE),
    ],
    48,
)
f.finish()

# Figure 37 — throughput
f = Fig("throughput", 239)
f.section(
    13,
    "Median throughput in decisions per second",
    B,
    "Three trials per configuration",
)
names = ["Apple M2 · CPU", "Apple M2 · MPS", "PC · CPU", "RTX 2060 SUPER · CUDA"]
f.bars(
    24,
    names,
    [round(k["median_dps"]) for k in d["hardware"]],
    [B, P, B, P],
    2000,
    [0, 500, 1000, 1500, 2000],
    146,
    264,
    23,
)
f.table(
    140,
    [
        "Configuration",
        "Total time",
        "Collection",
        "Updates",
    ],
    [
        [s]
        + [
            num(r[k]) + " s"
            for k in ("median_seconds", "collection_seconds", "update_seconds")
        ]
        for s, r in zip(names, d["hardware"])
    ],
    [156, 104, 104, 106],
    19.4,
)
f.finish()

# Figure 38 — cost
f = Fig("cost", 225)
f.section(
    13,
    "Training settings and results by session",
    B,
    "Mac M2 CPU",
)
seances = compl["seances"]
act = [s["retained"] for s in seances]
choices = [f"{s['span']} + {s['guard']}" for s in seances]
minutes, secondes = divmod(round(d["practice_seconds"]), 60)
f.table(
    23,
    [
        "Session",
        "Target + margin",
        "Walls",
        "Decisions",
        "Retained actors",
    ],
    [
        [
            str(i + 1),
            choices[i],
            "Yes" if seances[i]["parois"] else "No",
            n(int(a["ppo_samples"])),
            n(act[i]),
        ]
        for i, a in enumerate(d["sessions"])
    ],
    [73, 104, 76, 101, 116],
    19,
    {3: ORANGE, 4: ORANGE, 6: ORANGE},
)
f.metrics(
    182,
    [
        (
            n(d["runs"][-1][-1]),
            "Training decisions",
            P,
        ),
        (
            f"{minutes} min {secondes} s",
            "Estimated active time",
            B,
        ),
        (n(sum(act)), "Retained actors", G),
    ],
    41,
)
f.finish()

# Figure 39 — matched-window
f = Fig("matched-window", 182)
f.section(
    12,
    "Score after 6,000 frames excluding menus",
    B,
    "Reference start",
)
f.bars(
    25,
    [
        "October phase 7",
        "General model",
        "Timed",
        "Hybrid",
    ],
    compl["fenetre"]["scores"],
    [B, P, ORANGE, G],
    16000,
    [0, 4000, 8000, 12000, 16000],
    113,
    299,
    22,
)
f.pill(
    0,
    142,
    470,
    "At this point, the hybrid controller scored 5,800 points more than the phase 7 model.",
    ORANGE,
    37,
    10.5,
)
f.finish()

# Figure 40 — rebuild
f = Fig("rebuild", 201)
f.row(
    1,
    [
        (
            9,
            "Game copy",
            "Verified local",
            "version",
            B,
        ),
        (
            4,
            "Snes9x",
            "Build core",
            "and test buttons",
            B,
        ),
        (
            3,
            "Weights",
            "reperes.npz",
            "Digest verified",
            P,
        ),
        (
            11,
            "Evaluation",
            "Compare buttons",
            "and actor switches",
            G,
        ),
    ],
)
f.strip(96, 2)
f.labelart(177)
f.finish()

# Figure 41 — outlook
f = Fig("outlook", 164)
f.strip(1, 1)
f.labelart(82)
f.table(
    111,
    ["Reference run", "Recovery after deviation", "Second loop"],
    [["Reproduced", "Unconfirmed", "Start observed"]],
    [140, 190, 140],
    26,
)
f.finish()


camera = json.loads((root / "camera.json").read_text())
# Figure 4 — camera
f = Fig("camera", 245)
f.frame(0, 1, "ready", 106)
f.panel(
    114,
    1,
    355.5,
    92,
    "A",
    "Preprocessing each frame in the observation",
    B,
)
for i, (size, unit) in enumerate(
    [
        ("256 × 224", "RGB frame"),
        ("256 × 224", "Grayscale"),
        ("84 × 84", "Bilinear resizing"),
    ]
):
    x = 124 + i * 118
    f.rect(x, 35, 99, 48, WL)
    f.text(x + 49, 55, size, 12, B[2], True)
    f.text(x + 49, 71, unit, 9.5, ENCRE)
    if i < 2:
        f.arrow(x + 102, 59, x + 114, 59)
for j, data in enumerate(camera["stack"]):
    x = j * 120
    side = 110
    f.rect(x, 103, side, side, "000000", r=0)
    for row, values in enumerate(data):
        for index, z in enumerate(values):
            if z:
                f.c.setFillGray(z / 255)
                f.c.rect(
                    x + index * side / 84,
                    f.h - 103 - (row + 1) * side / 84,
                    side / 84,
                    side / 84,
                    fill=1,
                    stroke=0,
                )
    delta = (
        "First array"
        if j == 0
        else str(camera["changed"][j - 1]) + " changed pixels"
    )
    f.text(x + 55, 229, "Frame " + n(1133 + j), 9.5, ENCRE, True)
    f.text(x + 55, 241, delta, 9.4, S, maxw=106)
f.finish()


# Figure 42 — fixed-inputs
f = Fig("fixed-inputs", 214)
f.section(
    13,
    "A   Time by batch size",
    P,
    "Median time for five passes",
)
f.table(
    25,
    [
        "Hardware",
        "Batches of 512 samples",
        "One batch of 8,192",
    ],
    [
        [s, num(row["large512"]) + " ms", num(row["large8192"]) + " ms"]
        for s, row in zip(names, ap["fixed_ms"])
    ],
    [154, 150, 166],
    21.2,
)
f.panel(
    0.5,
    139,
    469,
    74,
    "B",
    "Update count over five passes through 8,192 samples",
    B,
)
for k in range(16):
    f.rect(12 + 13 * k, 169, 11, 11, B[3], r=1)
f.rect(12, 190, 206, 11, P[3], r=1)
f.text(
    233,
    179,
    "16 batches per pass × 5 = 80 updates",
    10.3,
    B[2],
    True,
    "l",
    226,
)
f.text(
    233,
    200,
    "1 batch per pass × 5 = 5 updates",
    10.3,
    P[2],
    True,
    "l",
    226,
)
f.finish()

# Figure 43 — lineage
f = Fig("lineage", 207)
f.section(
    13,
    "Parameter origins for each training campaign",
    P,
    "Target and margin in decisions",
)
for j, (label, sub, C, route, title, subr) in enumerate(
    [
        (
            "230,400",
            "decisions on M2",
            B,
            "Initial segments",
            "Stage 2 reached",
            "Target 56, margin 42",
        ),
        (
            "422,400",
            "decisions on M2",
            P,
            "Fixed durations",
            "Two complete runs",
            "Target 50, margin 38",
        ),
        (
            "230,400",
            "decisions on M2",
            G,
            "Visual thresholds",
            "Ten stages cleared",
            "Target 45, margin 28",
        ),
    ]
):
    y = 26 + j * 62
    for x, a, b, w in [
        (0, label, sub, 144),
        (164, route, subr, 144),
        (
            328,
            title,
            ["Decision 2,944", "Two timed versions", "Visual switches"][j],
            142,
        ),
    ]:
        f.rect(x, y, w, 53, C[0], r=5)
        f.text(x + w / 2, y + 22, a, 11, C[2], True, maxw=w - 10)
        f.text(x + w / 2, y + 39, b, 9.8, ENCRE, maxw=w - 10)
    for x in (147, 311):
        f.arrow(x, y + 26, x + 14, y + 26, C[3])
f.finish()

# Figure 44 — one-cycle
f = Fig("one-cycle", 199)
f.panel(
    0.5,
    1,
    469,
    197,
    "A",
    "Excerpt from the control loop with visual switching",
    B,
)
rows = [
    (
        "inputs[:112] = observe(game, previous)",
        "Read 112 state variables",
        B,
    ),
    ("logits = predict(actor, inputs)", "Compute 15 logits", P),
    ("mask = pad(pick(logits))", "Encode buttons in a bitmask", P),
    ("game.run(mask, 4, 1)", "Simulate four frames", ORANGE),
    (
        "passed = crossed(screen(game), gate)",
        "Test the 8 × 8 tile",
        G,
    ),
    (
        "if passed: index += 1",
        "Switch if the test passes",
        G,
    ),
]
for j, (code, desc, C) in enumerate(rows):
    y = 30 + j * 27
    f.rect(10, y, 449, 23, WL, r=3)
    f.dot(23, y + 11.5, 7.5, C[3])
    f.text(23, y + 14.5, j + 1, 9.4, WL, True)
    f.text(40, y + 15.5, code, 10.3, C[2], True, "l", 229)
    f.text(450, y + 15.5, desc, 10.2, S, False, "r", 177)
f.finish()
