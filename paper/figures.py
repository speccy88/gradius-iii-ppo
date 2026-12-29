"""Regenerate the bilingual figures from the included measurements and art.
Run from the directory containing main.tex. All measurements are local.
ReportLab coordinates below are in points from the top left.
"""

from pathlib import Path
from statistics import median
from math import hypot, floor, tanh, exp
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
import json, sys

root = Path(__file__).parent
FR = (root / "language").read_text().strip() == "fr"


def t(a, b):
    return b if FR else a


def n(x):
    return f"{x:,}".replace(",", " " if FR else ",")


def num(val, k=1):
    return f"{val:.{k}f}".replace(".", "," if FR else ".")


def pct(val, k=1):
    return num(val, k) + t("%", " %")


def tm(step):
    s = int((4341 + step * 4 - 1) / d["active_hz"])
    return f"{s//60:02d}:{s%60:02d}"


def cmd(mask):
    dirs = t(
        [
            "neutral",
            "up",
            "down",
            "left",
            "up-left",
            "down-left",
            "right",
            "up-right",
            "down-right",
        ],
        [
            "neutre",
            "haut",
            "bas",
            "gauche",
            "haut-gauche",
            "bas-gauche",
            "droite",
            "haut-droite",
            "bas-droite",
        ],
    )
    k = mask & 240
    return (
        dirs[[0, 16, 32, 64, 80, 96, 128, 144, 160].index(k)]
        + "   "
        + " + ".join(
            name for bit, name in ((1, "B"), (2, "Y"), (256, "A")) if mask & bit
        )
    )


d = json.loads((root / "study.json").read_text())
cal = json.loads((root / "calibration.json").read_text())
out = root / "figures"
out.mkdir(exist_ok=True)
for name, wt in [("Med", 500), ("Bold", 800)]:
    fm.registerFont(TTFont(name, str(root / "fonts" / f"Nunito{wt}.ttf")))
I = "132D51"
S = "425975"
WL = "FFFFFF"
LINE = "D6E4EF"
B = ("EAF6FF", "68ADFA", "104F9F", "237AD2")
G = ("E5FAF3", "46C6A2", "006655", "069B7D")
P = ("F3EEFF", "AE91FE", "6035A6", "8154CC")
O = ("FFF6DE", "EAB24B", "8F5000", "D8880D")
R = ("FFEEEB", "F59686", "AA3E36", "D35746")
pal = [B, P, O, G]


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
        self.c.setTitle(key.replace("-", " ").title())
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

    def text(self, x, y, s, size=10, color=I, bold=False, align="c", maxw=None):
        s = str(s)
        font = "Bold" if bold else "Med"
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
            str(root / file),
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
            self.text(x + w / 2, y + 66, a, 9.5, I, False, maxw=w - 8)
            self.text(x + w / 2, y + 79, b, 9.5, I, False, maxw=w - 8)
            if j < m - 1:
                self.arrow(x + w + 2, y + h / 2, x + w + 14, y + h / 2, S)

    def metrics(self, y, items, h=49, x=0, w=W):
        z = (w - 6 * (len(items) - 1)) / len(items)
        for k, (measure, title, C) in enumerate(items):
            l = x + k * (z + 6)
            self.rect(l, y, z, h, C[0], r=5)
            self.text(l + z / 2, y + h * 0.49, measure, 15.3, C[2], True, maxw=z - 8)
            self.text(l + z / 2, y + h * 0.81, title, 9.7, S, False, maxw=z - 8)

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
                    (C[2] if C else (B[2] if j == 0 else I)),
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
            self.text(
                end + 5,
                b + 3.3,
                values[i] if values else n(num),
                10,
                I,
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
        self.text(1, y, title, 11, C[2], True, "l")
        if suffix:
            self.text(W - 1, y, suffix, 9.5, S, False, "r")

    def labelart(self, y, right=False):
        text = t("AI illustration", "Illustration IA")
        x = 387 if right else 8
        self.rect(x, y, 75, 15, "142841", r=4)
        self.text(x + 37.5, y + 10.4, text, 8.6, WL, True)


f = Fig("flight-plan", 322)
f.art(0, "horizon")
f.labelart(133)
f.row(
    164,
    [
        (
            2,
            "Snes9x",
            t("Game memory", "Mémoire du jeu"),
            t("and video", "et images"),
            B,
        ),
        (
            3,
            t("Neural actor", "Acteur neuronal"),
            t("112 inputs", "112 entrées"),
            t("Two hidden layers", "2 couches cachées"),
            P,
        ),
        (
            1,
            t("Controller", "Manette"),
            t("One command", "Une commande"),
            t("held for 4 frames", "durant 4 images"),
            O,
        ),
        (
            7,
            t("Visual cue", "Repère visuel"),
            t("Keep this actor", "Garder cet acteur"),
            t("or switch", "ou passer au suivant"),
            G,
        ),
    ],
)
f.metrics(
    263,
    [
        (t("10 / 10", "10 sur 10"), t("stages cleared", "niveaux réussis"), G),
        (n(391400), t("points", "points"), B),
        ("0", t("lives lost", "vie perdue"), G),
        (n(1050), t("actors in sequence", "acteurs successifs"), P),
    ],
    h=57,
)
f.finish()

f = Fig("first-encounter", 226)
f.frame(0, 1, 1170, 256)
for j, (ico, title, sub, C) in enumerate(
    [
        (
            0,
            t("Read the position", "Lire la position"),
            t("The ship is near the left edge.", "Le vaisseau longe le bord gauche."),
            B,
        ),
        (
            5,
            t("Check the power meter", "Lire la jauge"),
            t("Look at the bottom of the screen.", "Elle se trouve en bas de l’écran."),
            O,
        ),
        (
            1,
            t("Read one command", "Lire une commande"),
            cmd(d["actions"]["1170"][-1][0]),
            P,
        ),
        (
            6,
            t("Find this frame", "Retrouver cette image"),
            t("Film", "Film")
            + "  "
            + tm(1170)
            + "     /     "
            + t("decision ", "décision ")
            + n(1170),
            G,
        ),
    ]
):
    y = 1 + j * 57
    f.rect(265, y, 205, 52, C[0], r=5)
    f.icon(290, y + 26, ico, 35)
    f.text(314, y + 20, title, 11, C[2], True, "l", 151)
    f.text(314, y + 36, sub, 9.4, I, False, "l", 151)
f.finish()


f = Fig("button-test", 221)
for j, (name, title, C) in enumerate(
    [
        ("ready", t("Starting state", "Départ commun"), B),
        ("button-y", t("Eight frames with Y", "Huit images avec Y"), O),
        ("button-a", t("Eight frames with A", "Huit images avec A"), G),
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
        t("Meter  ", "Jauge  ")
        + str(m["meter"])
        + "    /    "
        + t("Weapon  ", "Arme  ")
        + str(m["weapon"]),
        10,
        C[2],
        True,
    )
    f.text(
        x + 76,
        198,
        [
            t("Missile selected", "Missile sélectionné"),
            t("Meter still lit", "Jauge encore allumée"),
            t("Missiles equipped", "Missiles équipés"),
        ][j],
        10,
        I,
    )
    f.text(x + 76, 212, n(m["score"]) + t(" points", " points"), 9, S)
f.finish()

f = Fig("cnn", 218)
f.panel(
    0.5,
    1,
    469,
    132,
    "A",
    t(
        "Four observations enter the same filter",
        "Un même filtre lit les quatre observations",
    ),
    B,
)
for j, (title, w, maps, kernel, step) in enumerate(
    [
        (t("Stack", "Pile"), 84, 4, None, None),
        ("Conv 1", 20, 32, 8, 4),
        ("Conv 2", 9, 64, 4, 2),
        ("Conv 3", 7, 64, 3, 1),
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
        I,
        True,
        maxw=106,
    )
    f.text(
        x,
        117,
        t("Time samples", "Instants successifs")
        if not j
        else str(kernel)
        + " × "
        + str(kernel)
        + t("    stride ", "    pas ")
        + str(step),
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
    t(
        "The last feature maps become one vector",
        "Les dernières cartes forment un seul vecteur",
    ),
    P,
)
for j, (s, v) in enumerate(
    [
        (t("Flatten", "Aplatir"), n(3136)),
        (t("Dense + ReLU", "Dense + ReLU"), "512"),
        (t("Policy", "Politique"), "9 + 2 + 2 + 2"),
        (t("Value", "Valeur"), "1"),
    ]
):
    x = [13, 142, 274, 381][j]
    w = [104, 106, 95, 76][j]
    f.rect(x, 171, w, 37, WL)
    f.text(x + w / 2, 185, s, 10.3, P[2], True)
    f.text(x + w / 2, 200, v, 10, I)
    if j == 0:
        f.arrow(121, 189, 138, 189, P[3])
f.arrow(252, 189, 270, 189, P[3])
f.text(375, 193, "+", 11, P[2], True)
f.finish()

f = Fig("one-filter", 188)
f.panel(
    0.5,
    1,
    469,
    186,
    "A",
    t(
        "A toy filter that responds to a bright edge on the right",
        "Un filtre fictif qui réagit à un bord clair à droite",
    ),
    P,
)
for k, (name, x, arr) in enumerate(
    [
        (t("Input patch", "Extrait"), 19, [[0, 1, 3], [0, 1, 3], [0, 1, 3]]),
        (t("Weights", "Poids"), 146, [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]),
        (t("Products", "Produits"), 273, [[0, 0, 3], [0, 0, 3], [0, 0, 3]]),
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
            f.text(x + c * 29 + 13, 70 + r * 29, a, 12, I, True)
    if k < 2:
        f.text(x + 105, 101, "×" if not k else "=", 18, P[2], True)
f.arrow(363, 95, 383, 95, P[3])
f.rect(389, 62, 64, 66, G[0], G[1])
f.text(421, 81, t("Sum", "Somme"), 10.5, G[2], True)
f.text(421, 109, "9", 23, G[2], True)
f.text(
    234,
    166,
    t(
        "Reversed edge     −9  becomes  0  after ReLU",
        "Bord inversé     −9  devient  0  après la ReLU",
    ),
    11,
    I,
    True,
)
f.finish()

f = Fig("october", 264)
f.section(
    12,
    t("Score in the short evaluation", "Score dans l’évaluation courte"),
    B,
    t("Points, up to 1,500 decisions", "Points, au plus 1 500 décisions"),
)
f.bars(
    23,
    [t("No input", "Sans action"), t("Random mean", "Hasard, moyenne")]
    + [t("Phase ", "Phase ") + str(i) for i in (1, 2, 5, 6, 7, 8, 9, 10)],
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
    t(
        "Phase 7     •     8 capsules     /     2 activations     /     2 deaths     /     stopped at the time limit",
        "Phase 7     •     8 capsules     /     2 activations     /     2 morts     /     arrêt à la limite de temps",
    ),
    G,
    33,
    10.8,
)
f.finish()

f = Fig("decimal", 190)
f.panel(
    0.5,
    1,
    469,
    107,
    "A",
    t(
        "One score stored as three pairs of digits",
        "Un score stocké en trois paires de chiffres",
    ),
    B,
)
for j, (pair, mult, desc) in enumerate(
    [
        ("00", "× 1", t("units", "unités")),
        ("02", "× 100", t("hundreds", "centaines")),
        ("01", "× " + n(10000), t("ten thousands", "dizaines de milliers")),
    ]
):
    x = 12 + j * 104
    f.rect(x, 32, 98, 64, WL)
    f.text(x + 49, 53, pair, 16, B[2], True)
    f.text(x + 49, 70, mult, 10.5, I, True)
    f.text(x + 49, 85, desc, 9, S, maxw=90)
    if j < 2:
        f.text(x + 101, 68, "+", 10, B[2], True)
f.arrow(324, 65, 350, 65, B[3])
f.text(404, 61, n(10200), 19, G[2], True)
f.text(404, 79, t("points", "points"), 10, S)
f.metrics(
    118,
    [
        (t("201 read", "201 lus"), t("reversed order", "ordre inversé"), R),
        (num(-96.99, 2), t("false reward", "fausse récompense"), R),
        ("+3", t("expected reward", "récompense attendue"), G),
    ],
    68,
)
f.finish()

f = Fig("seventeen-attempts", 226)
f.section(
    12,
    t(
        "Selection index in the October report",
        "Indice de sélection du rapport d’octobre",
    ),
    P,
    t("Higher is better", "Une valeur élevée est préférable"),
)
f.bars(
    26,
    [
        t("Phase 7", "Phase 7"),
        t("Average 7 + 34*", "Moyenne 7 + 34*"),
        t("Anchored practice", "Exercices avec ancrage"),
        t("Average 7 + 9 + 10", "Moyenne 7 + 9 + 10"),
        t("KL anchor", "Ancrage KL"),
        t("Ensemble", "Ensemble"),
        t("KL limit", "Plafond KL"),
        t("Imitation", "Imitation"),
        t("Further PPO", "Poursuite de PPO"),
    ],
    [19540, 19360, 18620, 18480, 17840, 17200, 17000, 16780, 13280],
    [G, P, O, P, P, P, P, B, R],
    20000,
    [0, 5000, 10000, 15000, 20000],
    125,
    295,
    20,
)
f.finish()

f = Fig("two-lessons", 202)
for j, (label, C, things) in enumerate(
    [
        (
            t("Imitation learning", "Apprentissage par imitation"),
            B,
            [
                (
                    8,
                    t("Demonstration", "Démonstration"),
                    t("A reference trajectory", "Une trajectoire modèle"),
                ),
                (
                    1,
                    t("Label", "Étiquette"),
                    t("Which button was used?", "Quelle touche a servi ?"),
                ),
                (
                    3,
                    t("Learning signal", "Signal d’apprentissage"),
                    t("Match that decision", "Reproduire ce choix"),
                ),
            ],
        ),
        (
            t("Reinforcement learning", "Apprentissage par renforcement"),
            G,
            [
                (
                    3,
                    t("Current policy", "Politique actuelle"),
                    t("Try a command", "Essayer une commande"),
                ),
                (
                    2,
                    t("Snes9x", "Snes9x"),
                    t("Observe what follows", "Observer les conséquences"),
                ),
                (
                    10,
                    t("Learning signal", "Signal d’apprentissage"),
                    t("Improve expected return", "Améliorer le gain espéré"),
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
        f.text(x + 70, y + 78, b, 9.2, I, maxw=133)
        if h < 2:
            f.arrow(x + 141, y + 59, x + 154, y + 59, C[3])
f.finish()


f = Fig("snes9x-loop", 219)
f.row(
    1,
    [
        (
            3,
            t("A   Python actor", "A   Acteur Python"),
            t("Choose a pad mask", "Choisir les touches"),
            t("from observation", "selon l’observation"),
            P,
        ),
        (
            4,
            t("C++ bridge", "Pont C++"),
            "ctypes",
            t("Hold the mask", "Maintenir le masque"),
            B,
        ),
        (
            2,
            t("Snes9x core", "Cœur Snes9x"),
            "retro_run()",
            t("4 calls", "4 appels"),
            O,
        ),
        (
            8,
            t("Outputs", "Sorties"),
            t("Game memory", "Mémoire du jeu"),
            t("and pixels", "et pixels"),
            G,
        ),
    ],
)
f.line(417, 92, 417, 109, G[3], 1.1)
f.line(417, 109, 54, 109, G[3], 1.1)
f.arrow(54, 109, 54, 92, G[3])
f.rect(134, 97, 202, 23, WL)
f.text(
    235,
    112,
    t("Read the new state and repeat", "Lire le nouvel état et recommencer"),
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
    t("What happens at power-on?", "Que se passe-t-il au démarrage ?"),
    B,
)
for j, (x, w, l, v, C) in enumerate(
    [
        (
            10,
            134,
            t("Default menus", "Menus par défaut"),
            n(4000) + t(" frames", " images"),
            B,
        ),
        (
            164,
            140,
            t("First forward target", "Première cible devant"),
            t("341 neutral frames", "341 images neutres"),
            O,
        ),
        (
            324,
            136,
            t("Live neural decisions", "Décisions du réseau"),
            n(37916) + t(" commands", " commandes"),
            G,
        ),
    ]
):
    f.rect(x, 158, w, 49, WL)
    f.text(x + w / 2, 177, l, 10.4, C[2], True, maxw=w - 10)
    f.text(x + w / 2, 193, v, 9.7, I)
    if j != 2:
        f.arrow(x + w + 3, 183, x + w + 16, 183)
f.finish()

f = Fig("four-frames", 226)
f.section(
    12,
    t("A   One command across four calls", "A   Une commande pour quatre appels"),
    B,
    t("First neural decision", "Première décision du réseau"),
)
bits = [("B", 1), ("Y", 2), (t("Up", "Haut"), 16), (t("Left", "Gauche"), 64)]
for i, (key, mask) in enumerate(bits):
    f.pill(i * 82, 24, 68, key + "   " + str(mask), B, 25, 11)
    if i < 3:
        f.text(i * 82 + 75, 40, "+", 11, I, True)
f.arrow(328, 36, 359, 36, B[3])
f.pill(369, 24, 100, t("Mask  83", "Masque  83"), P, 25, 11)
for i in range(4):
    x = i * 119
    f.rect(x, 59, 113, 63, G[0] if i == 3 else "F1F5F9")
    f.text(
        x + 56,
        76,
        t("Frame ", "Image ") + str(i + 1),
        10.8,
        G[2] if i == 3 else I,
        True,
    )
    f.text(x + 56, 93, "retro_run()", 9.7, S)
    f.text(
        x + 56,
        110,
        t("Read pixels", "Lire les pixels")
        if i == 3
        else t("Simulation", "Simulation"),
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
    t("One pixel in the RGB565 frame buffer", "Un pixel dans le tampon RGB565"),
    B,
)
for i, (start, bits, C, ch) in enumerate(
    [
        (0, 5, R, t("Red", "Rouge")),
        (5, 6, G, t("Green", "Vert")),
        (11, 5, B, t("Blue", "Bleu")),
    ]
):
    x = 16 + start * 27.5
    for k in range(bits):
        f.rect(x + k * 27.5, 166, 24, 19, C[3], r=3)
        f.text(x + k * 27.5 + 12, 179, 15 - start - k, 9.2, WL, True)
    f.text(x + 13.75 * bits, 206, ch + "    " + str(bits) + " bits", 10.2, C[2], True)
f.finish()

f = Fig("observation", 236)
f.section(
    12,
    t("The 112 values seen by one actor", "Les 112 valeurs que reçoit un acteur"),
    B,
    t("Grouped by role", "Par fonction"),
)
x = 0
for j, (q, label, C) in enumerate(
    [
        (16, t("Ship", "Vaisseau"), B),
        (8, t("Context", "Contexte"), O),
        (40, t("Five object descriptions", "Cinq descriptions d’objets"), P),
        (48, t("Two maps of nearby danger", "Deux cartes des dangers proches"), G),
    ]
):
    w = q * W / 112
    f.rect(x + 0.8, 22, w - 1.6, 28, C[3], r=3)
    f.text(
        x + w / 2,
        40,
        (str(q) + "  " + label) if q > 8 else q,
        10.5,
        WL,
        True,
        maxw=w - 5,
    )
    x += w
f.panel(
    0.5, 59, 222, 175, "A", t("One object, eight values", "Un objet, huit valeurs"), P
)
for k, (lab, a) in enumerate(
    [
        (t("Present?", "Présent ?"), "1"),
        (t("Relative offsets", "Écarts relatifs"), "2"),
        (t("Close-range offsets", "Écarts à courte distance"), "2"),
        (t("Velocity components", "Composantes de vitesse"), "2"),
        (t("Proximity", "Proximité"), "1"),
    ]
):
    f.rect(10, 91 + k * 28, 203, 23, WL)
    f.text(18, 106 + k * 28, lab, 10, I, False, "l")
    f.text(197, 106 + k * 28, a, 11.3, P[2], True)
f.panel(
    231,
    59,
    238.5,
    175,
    "B",
    t("Eight directions, three ranges", "Huit directions, trois distances"),
    G,
)
cx, cy = 303, 158
from math import pi, sin, cos

for a in (59, 40, 21):
    f.dot(cx, cy, a, WL, G[1])
for k in range(8):
    theta = pi / 8 + pi * k / 4
    f.line(cx, cy, cx + 59 * cos(theta), cy + 59 * sin(theta), G[1], 0.7)
for x, y in [(47, 0), (24, -23), (-16, 0), (-35, 35)]:
    f.dot(cx + x, cy + y, 3.1, R[3])
f.icon(cx, cy, 0, 21)
for j, s in enumerate(
    [
        t("Example map", "Carte fictive"),
        t("near  < 28", "près  < 28"),
        t("28 ≤ d < 62", "28 ≤ d < 62"),
        t("far  ≥ 62", "loin  ≥ 62"),
        t("game units", "unités du jeu"),
    ]
):
    f.text(415, 112 + 23 * j, s, 9.8, G[2] if not j else I, not j, maxw=87)
f.finish()

f = Fig("actor", 239)
f.section(
    12,
    t("Forward pass on the first decision", "Premier calcul du réseau"),
    P,
    t("Measured outputs", "Sorties mesurées"),
)
for j, (title, desc, C) in enumerate(
    [
        ("112", t("inputs", "entrées"), B),
        ("64", "tanh", P),
        ("64", "tanh", P),
        ("15", t("logits", "logits"), G),
    ]
):
    x = j * 122
    f.rect(x, 22, 104, 46, C[0])
    f.text(x + 52, 44, title, 17, C[2], True)
    f.text(x + 52, 59, desc, 10, I)
    if j < 3:
        f.arrow(x + 106, 45, x + 120, 45)
p = d["neural"]["1"]["probabilities"]
f.panel(
    0.5, 78, 252, 159, "A", t("Nine movement choices", "Neuf directions possibles"), P
)
for i, (x, y) in enumerate(
    [(1, 1), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1), (0, 0)]
):
    left = 10 + 81 * x
    top = 109 + 40 * y
    f.rect(left, top, 72, 36, P[3] if i == 8 else WL)
    f.text(
        left + 36,
        top + 14,
        t(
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
            ],
            [
                "Neutre",
                "Haut",
                "Haut-droite",
                "Droite",
                "Bas-droite",
                "Bas",
                "Bas-gauche",
                "Gauche",
                "Haut-gauche",
            ],
        )[i],
        9.5,
        WL if i == 8 else S,
        True,
        maxw=68,
    )
    f.text(left + 36, top + 29, pct(p[0][i]), 10.7, WL if i == 8 else I, True)
f.panel(261, 78, 208.5, 159, "B", t("Button probabilities", "Probabilités d’appui"), B)
for i, key in enumerate(["B", "Y", "A"]):
    val = p[i + 1][1]
    y = 120 + i * 33
    f.text(283, y + 4, key, 11, B[2], True)
    f.rect(298, y - 5, 104, 10, WL, r=3)
    f.rect(298, y - 5, 104 * val / 100, 10, G[3] if val > 50 else O[3], r=3)
    f.text(456, y + 4, pct(val), 10.3, I, True, "r")
f.text(
    365,
    218,
    t("Press B and Y. Release A.", "Appuyer sur B et Y. Relâcher A."),
    10.3,
    B[2],
    True,
)
f.finish()

f = Fig("advantage", 195)
f.panel(
    0.5,
    1,
    469,
    116,
    "A",
    t(
        "Two steps before the end of a toy episode",
        "Deux décisions avant la fin d’un épisode fictif",
    ),
    P,
)
for j, (ico, l, s, C) in enumerate(
    [
        (3, t("Now", "Maintenant"), "V = 2", P),
        (0, t("Next state", "État suivant"), "V = 3", B),
        (10, t("Finish", "Fin"), "V = 0", G),
    ]
):
    x = 11 + j * 167
    f.rect(x, 32, 112, 75, WL)
    f.icon(x + 56, 52, ico, 32)
    f.text(x + 56, 83, l, 10.4, C[2], True)
    f.text(x + 56, 98, s, 10.4, I)
    if j < 2:
        f.text(x + 139, 60, ["r = 1", "r = 4"][j], 10.2, I, True)
        f.arrow(x + 117, 70, x + 161, 70, C[3])
f.metrics(
    126,
    [
        (num(1 + 0.997 * 3 - 2, 3), t("first prediction error", "premier écart"), B),
        ("+1", t("last prediction error", "dernier écart"), P),
        (
            num(1 + 0.997 * 3 - 2 + 0.997 * 0.965, 3),
            t("first advantage", "premier avantage"),
            G,
        ),
        (
            num(1 + 0.997 * 3 + 0.997 * 0.965, 3),
            t("critic target", "cible du critique"),
            G,
        ),
    ],
    67,
)
f.finish()

f = Fig("ppo", 219)
f.section(
    12,
    t("PPO objective for one decision", "Objectif de PPO pour une décision"),
    P,
    t("Illustrative advantages of +1 and −1", "Avantages fictifs de +1 et −1"),
)


def xy(x, y):
    return 47 + (x - 0.4) * 330, 97 - y * 48


for x in [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6]:
    a, _ = xy(x, 0)
    f.line(
        a,
        23,
        a,
        171,
        O[3] if x in [0.8, 1.2] else LINE,
        0.8,
        [3, 2] if x in [0.8, 1.2] else None,
    )
    f.text(a, 185, num(x), 9.6, S)
for y in [-1, 0, 1]:
    _, b = xy(1, y)
    f.line(47, b, 443, b, S if not y else LINE, 0.7)
    f.text(36, b + 3.5, str(y), 10, S, True, "r")
for start, end, fun, C in [
    (0.4, 1.2, lambda x: x, G),
    (1.2, 1.6, lambda x: 1.2, G),
    (0.4, 0.8, lambda x: -0.8, R),
    (0.8, 1.6, lambda x: -x, R),
]:
    f.line(*xy(start, fun(start)), *xy(end, fun(end)), C[3], 2.8)
f.dot(*xy(1.5, 1.2), 3.8, G[3], WL)
f.dot(*xy(0.8, -0.8), 3.8, R[3], WL)
f.text(408, 57, t("Gain capped", "Gain plafonné"), 9.6, G[2], True)
f.text(107, 153, t("Clipped", "Écrêtage"), 9.6, R[2], True)
f.text(107, 47, t("Advantage +1", "Avantage +1"), 10, G[2], True)
f.text(390, 125, t("Advantage −1", "Avantage −1"), 10, R[2], True)
f.text(
    235,
    208,
    t(
        "New probability divided by the previous probability",
        "Nouvelle probabilité divisée par la probabilité précédente",
    ),
    10.5,
    I,
    True,
)
f.finish()


f = Fig("reward", 206)
f.panel(
    0.5,
    1,
    469,
    121,
    "A",
    t(
        "One safe move earns 300 points and a capsule",
        "Une décision qui rapporte 300 points et une capsule",
    ),
    G,
)
for j, (v, l, C) in enumerate(
    [
        ("+3", t("Score gain", "Points gagnés"), B),
        ("+4", t("New meter slot", "Jauge avancée"), G),
        ("+" + num(0.03, 2), t("Step bonus", "Prime par pas"), O),
        (num(7.03, 2), t("Subtotal", "Sous-total"), P),
    ]
):
    x = 11 + j * 116
    f.rect(x, 32, 100, 46, WL)
    f.text(x + 50, 52, v, 13, C[2], True)
    f.text(x + 50, 69, l, 9.5, I)
    if j == 2:
        f.text(x + 108, 59, "=", 11, I, True)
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
        ("−6", t("death before shaping", "mort avant ajustement"), R),
        ("+3", t("finish the exercise alive", "exercice terminé en vie"), G),
        (
            "× " + num(0.29, 2),
            t("optional terrain term", "terme de terrain facultatif"),
            O,
        ),
    ],
    71,
)
f.finish()

f = Fig("general", 238)
f.section(
    12,
    t("A   Four saved general policies", "A   Quatre versions du réseau général"),
    B,
    t("Scores after at most 1,500 decisions", "Scores après au plus 1 500 décisions"),
)
lab = [
    t("0.81 M", "0,81 M"),
    t("1.44 M", "1,44 M"),
    t("2.94 M", "2,94 M"),
    t("4.03 M", "4,03 M"),
]
f.table(
    20,
    [
        t("Training decisions", "Décisions de pratique"),
        t("Most likely actions", "Choix les plus probables"),
        t("Mean of 5 draws", "Moyenne de 5 tirages"),
    ],
    [[s, n(a), n(b)] for s, (a, b) in zip(lab, d["general"])],
    [145, 167, 158],
    19.6,
    {4: G},
)
f.section(
    139,
    t("B   Mask inputs and play again", "B   Masquer des entrées et rejouer"),
    P,
    t("25 draws per case", "25 tirages par condition"),
)
f.bars(
    148,
    [
        t("Intact", "Complet"),
        t("No objects", "Sans objets"),
        t("No clock", "Sans horloge"),
    ],
    d["ablation"][-1],
    [G, R, P],
    12000,
    [0, 3000, 6000, 9000, 12000],
    105,
    305,
    23,
)
f.finish()

f = Fig("guard", 219)
f.panel(
    0.5,
    1,
    469,
    126,
    "A",
    t(
        "One practice attempt, starting at a saved state",
        "Un essai à partir d’un état sauvegardé",
    ),
    B,
)
f.icon(33, 62, 9, 40)
f.arrow(56, 62, 70, 62)
f.rect(75, 45, 230, 36, P[3])
f.rect(308, 45, 144, 36, O[3])
f.text(190, 66, t("45 decisions to keep", "45 décisions à conserver"), 11, WL, True)
f.text(380, 66, t("28 more to check", "28 de plus à vérifier"), 10.5, WL, True)
f.line(306, 35, 306, 111, I, 1, [2, 3])
f.text(185, 102, t("Proposed handoff", "Relais proposé"), 10.3, I, True)
f.arrow(242, 99, 300, 99)
f.text(380, 103, t("Survival check", "Test de survie"), 10, O[2], True)
for j, (l, r, C) in enumerate(
    [
        (
            t("Crash during the extension", "Accident dans la marge"),
            t("Reject this candidate", "Rejeter ce candidat"),
            R,
        ),
        (
            t("Survive all 73 decisions", "Survivre aux 73 décisions"),
            t("Rank, then look for a cue", "Classer et chercher un repère"),
            G,
        ),
    ]
):
    y = 136 + j * 43
    f.rect(0, y, W, 36, C[0])
    f.icon(22, y + 18, 6 if not j else 11, 29)
    f.text(46, y + 22, l, 10.5, C[2], True, "l")
    f.arrow(220, y + 18, 250, y + 18, C[3])
    f.text(264, y + 22, r, 10.5, C[2], True, "l")
f.finish()

f = Fig("three-routes", 197)
f.table(
    1,
    [
        t("A    Route", "A    Trajet"),
        t("Actors", "Acteurs"),
        t("Decisions", "Décisions"),
        t("Score", "Score"),
        t("Losses", "Morts"),
    ],
    [
        [s, n(r[4]), n(r[3]), n(r[0]), str(r[1])]
        for s, r in zip(
            t(
                ["Timed", "Timed branch", "Visual handoffs"],
                ["Minuté", "Variante minutée", "Repères visuels"],
            ),
            d["runs"],
        )
    ],
    [151, 74, 90, 91, 64],
    24,
    {3: G},
)
f.panel(
    0.5,
    105,
    469,
    90,
    "B",
    t("Two forward targets can tie", "Deux cibles peuvent être à égalité"),
    O,
)
for j, (x, y) in enumerate([(79, 6), (27, 86)]):
    f.rect(10 + 230 * j, 136, 219, 47, WL)
    f.text(119 + 230 * j, 154, t("Target ", "Cible ") + str(j + 1), 10.6, O[2], True)
    f.text(119 + 230 * j, 173, f"{x} + {num(.65,2)} × {y} = {num(82.9)}", 11.3, I, True)
f.finish()

f = Fig("cue-rule", 217)
f.row(
    1,
    [
        (
            2,
            "A   256 × 224",
            t("A raw frame", "Une image brute"),
            t("from Snes9x", "de Snes9x"),
            B,
        ),
        (
            7,
            t("896 tiles", "896 cases"),
            t("Sum the light", "Additionner la lumière"),
            t("in each 8 × 8 tile", "dans chaque carré 8 × 8"),
            B,
        ),
        (
            6,
            t("Contrast", "Contraste"),
            t("Outside the range", "Hors des valeurs"),
            t("seen so far?", "déjà vues ?"),
            O,
        ),
        (
            9,
            t("Save one rule", "Garder une règle"),
            t("Tile, direction", "Case, sens"),
            t("and threshold", "et seuil"),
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
    t("What remains during a game?", "Que reste-t-il pendant la partie ?"),
    P,
)
f.rect(13, 133, 144, 64, WL)
f.icon(42, 165, 7, 41)
f.text(108, 159, t("Measure", "Mesurer"), 10.3, P[2], True)
f.text(108, 174, t("one tile", "une case"), 10.3, P[2], True)
for j, (decision, effect, C) in enumerate(
    [
        (t("Within range", "Même plage"), t("Same actor", "Même acteur"), B),
        (t("Crossed", "Seuil franchi"), t("Next actor", "Acteur suivant"), G),
    ]
):
    y = 135 + j * 40
    f.arrow(159, 165, 200, y + 13, C[3])
    f.pill(205, y, 111, decision, C, 26)
    f.arrow(319, y + 13, 338, y + 13, C[3])
    f.pill(343, y, 114, effect, C, 26)
f.finish()

f = Fig("flash", 266)
for i, j in enumerate((13570, 13571, 13572)):
    x = 159 * i
    f.frame(x, 23, j, 152)
    if i < 2:
        f.rect(
            x + 32 * 152 / 256 - 1,
            23 + 128 * 152 / 256 - 1,
            8 * 152 / 256 + 2,
            8 * 152 / 256 + 2,
            None,
            "45FFC6",
            0.3,
            1.35,
        )
        f.arrow(x + 45, 23 + 98, x + 26, 23 + 82, "45FFC6")
    f.text(x + 76, 13, t("Decision ", "Décision ") + n(j), 10.7, I, True)
    mask, xx, yy, score, bright = d["actions"][str(j)][-1]
    f.pill(x, 161, 152, cmd(mask), P if i < 2 else G, 21)
f.section(
    199,
    t(
        "Actor 319    /    Light at the end of its passage",
        "Acteur 319    /    Lumière en fin de passage",
    ),
    P,
    t("Percent of maximum", "Pourcentage du maximum"),
)
values = [
    d["brightness"][-2],
    d["gate"]["previous_extreme"],
    d["gate"]["twice_threshold"] / 2,
    d["gate"]["boundary"],
]
f.metrics(
    207,
    [
        (pct(100 * b / 11968), lab, C)
        for b, lab, C in zip(
            values,
            t(
                ["Prior reading", "Previous peak", "Threshold", "Trigger"],
                ["Mesure précédente", "Maximum antérieur", "Seuil", "Déclenchement"],
            ),
            [B, B, O, G],
        )
    ],
    57,
)
f.finish()

f = Fig("practice", 259)
f.section(
    12,
    t("Retry events by practice starting stage", "Reprises selon le niveau de départ"),
    B,
    t("One event per failed attempt", "Une reprise par échec consigné"),
)
f.bars(
    23,
    [t("Stage ", "Niveau ") + str(k + 1) for k in range(10)],
    [r["retries"] for r in d["stages"]],
    [R if j == 6 else O if j in (2, 7, 8) else B for j in range(10)],
    160,
    [0, 40, 80, 120, 160],
    70,
    355,
    16.2,
)
f.metrics(
    208,
    [
        (n(1669), t("attempts started", "essais lancés"), B),
        (n(1281), t("accepted in training", "passages validés"), P),
        ("231", t("later removed", "retirés ensuite"), R),
        (n(1050), t("retained", "conservés"), G),
    ],
    49,
)
f.finish()

f = Fig("bestiary", 236)
f.image("assets/foes.jpg", 0, 1, W, W * 793 / 1983, 6)
f.labelart(165, True)
for j, s in enumerate(
    t(
        ["Drones", "Stone heads", "Vines", "Cell"],
        ["Drones", "Têtes de pierre", "Lianes", "Cellule"],
    )
):
    f.pill(j * 119, 198, 113, chr(65 + j) + "    " + s, pal[j], 33, 10.5)
f.finish()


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
        ("+" + n(st["gain"]), t("points won", "points gagnés"), G),
        (n(st["exits"]), t("handoffs", "relais visuels"), P),
        (
            n(st["retries"]),
            t("retry", "reprise") if st["retries"] == 1 else t("retries", "reprises"),
            O,
        ),
        (n(st["backtracks"]), t("backtracks", "retours en arrière"), B),
    ]
    for b, (stat, lab, C) in enumerate(stats):
        y = 166 + 47.5 * b
        f.rect(187, y, 96, 42, C[0])
        f.text(235, y + 18, stat, 13, C[2], True)
        f.text(235, y + 33, lab, 9.2, I, False, maxw=90)
    f.finish()

f = Fig("proof", 220)
for k, (shot, name) in enumerate(
    [
        (37916, t("Last command", "Dernière commande")),
        ("after-2600", t("Credits", "Générique")),
        ("after-6750", t("Next challenge", "Défi suivant")),
    ]
):
    x = k * 159
    f.frame(x, 1, shot, 152)
    f.pill(x, 139, 152, name, [B, P, G][k], 22)
f.metrics(
    169,
    [
        (n(4000), t("menu frames", "images des menus"), B),
        ("341", t("waiting for a target", "attente de la cible"), O),
        (n(151664), t("under neural control", "sous contrôle neuronal"), P),
        (n(6908), t("neutral afterwards", "neutres ensuite"), G),
    ],
    49,
)
f.finish()

f = Fig("stress", 220)
f.section(
    13,
    t(
        "Successful clears in the paired stress study",
        "Victoires lors des tests de perturbation",
    ),
    B,
    t("Same changes for both controllers", "Mêmes changements pour les deux joueurs"),
)
records = d["robustness"]
f.table(
    24,
    [
        t("Change", "Perturbation"),
        t("Timed", "Minuté"),
        t("Visual", "Visuel"),
        t("Runs per policy", "Essais par joueur"),
    ],
    [
        [label, str(r[2]), str(s[2]), str(r[3])]
        for r, s, label in zip(
            records[:5],
            records[5:],
            t(
                [
                    "Standard start",
                    "Menu timing",
                    "Wait after menus",
                    "Longer press",
                    "Sampled actions",
                ],
                [
                    "Départ habituel",
                    "Décalage au menu",
                    "Attente après les menus",
                    "Appui prolongé",
                    "Actions tirées au sort",
                ],
            ),
        )
    ],
    [172, 82, 78, 138],
    23,
    {1: B, 3: G, 4: G},
)
f.metrics(
    170,
    [
        (
            "0 / 22",
            t("timed, altered starts or actions", "minuté, avec perturbation"),
            R,
        ),
        (
            "6 / 22",
            t("visual, altered starts or actions", "visuel, avec perturbation"),
            B,
        ),
        (
            "0 / 6",
            t("new effective action streams", "séquences réellement différentes"),
            O,
        ),
    ],
    48,
)
f.finish()

f = Fig("throughput", 239)
f.section(
    13,
    t("Training decisions per second", "Décisions d’apprentissage par seconde"),
    B,
    t("Median of three runs per device", "Médiane de trois essais par configuration"),
)
names = ["Apple M2 · CPU", "Apple M2 · MPS", "PC · CPU", "RTX 2060 SUPER"]
f.bars(
    24,
    names,
    [round(k["median_dps"]) for k in d["hardware"]],
    [B, P, B, P],
    2000,
    [0, 500, 1000, 1500, 2000],
    124,
    286,
    23,
)
f.table(
    140,
    [
        t("Configuration", "Configuration"),
        t("Wall time", "Temps total"),
        t("Collection", "Collecte"),
        t("Updates", "Mises à jour"),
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

f = Fig("cost", 225)
f.section(
    13,
    t("Visual practice in seven sessions", "Entraînement visuel en sept séances"),
    B,
    t("Apple M2 CPU", "Processeur du Mac M2"),
)
act = [293, 242, 15, 50, 169, 55, 226]
choices = ["45 + 28", "45 + 28", "15 + 12", "12 + 10", "36 + 26", "17 + 12", "36 + 26"]
f.table(
    23,
    [
        t("Session", "Séance"),
        t("Goal + guard", "Cible + marge"),
        t("Terrain", "Terrain"),
        t("Samples", "Décisions"),
        t("Retained actors", "Acteurs retenus"),
    ],
    [
        [
            str(i + 1),
            choices[i],
            t("Yes", "Oui") if i in (2, 3, 5) else t("No", "Non"),
            n(int(a["ppo_samples"])),
            n(act[i]),
        ]
        for i, a in enumerate(d["sessions"])
    ],
    [73, 104, 76, 101, 116],
    19,
    {3: O, 4: O, 6: O},
)
f.metrics(
    182,
    [
        (
            n(d["runs"][-1][-1]),
            t("exploratory decisions", "décisions exploratoires"),
            P,
        ),
        (
            t("31 min 39 s", "31 min 39 s"),
            t("estimated active time", "temps actif estimé"),
            B,
        ),
        (n(sum(act)), t("actors retained", "acteurs retenus"), G),
    ],
    41,
)
f.finish()

f = Fig("matched-window", 182)
f.section(
    12,
    t(
        "Points after 6,000 post-menu frames",
        "Points après 6 000 images de jeu hors menus",
    ),
    B,
    t("One fixed start", "Un départ fixe"),
)
f.bars(
    25,
    [
        t("October", "Octobre"),
        t("General", "Général"),
        t("Timed", "Minuté"),
        t("Visual", "Visuel"),
    ],
    [10200, 15000, 12100, 16000],
    [B, P, O, G],
    16000,
    [0, 4000, 8000, 12000, 16000],
    87,
    325,
    22,
)
f.pill(
    0,
    142,
    470,
    t(
        "The timed route clears all ten stages despite its lower opening score.",
        "Le trajet minuté termine les dix niveaux malgré un score initial plus faible.",
    ),
    O,
    37,
    10.5,
)
f.finish()

f = Fig("rebuild", 201)
f.row(
    1,
    [
        (
            9,
            t("Cartridge file", "Copie du jeu"),
            t("Local input", "Fichier local"),
            t("Verify the version", "Vérifier la version"),
            B,
        ),
        (
            4,
            "Snes9x",
            t("Build one core", "Compiler le cœur"),
            t("Test the buttons", "Tester les boutons"),
            B,
        ),
        (
            3,
            t("Weights", "Poids"),
            "reperes.npz",
            t("Check the files", "Vérifier les fichiers"),
            P,
        ),
        (
            11,
            t("Replay", "Rejouer"),
            t("Compare commands", "Comparer les touches"),
            t("and handoffs", "et les relais"),
            G,
        ),
    ],
)
f.strip(96, 2)
f.labelart(177)
f.finish()

f = Fig("outlook", 164)
f.strip(1, 1)
f.labelart(82)
f.metrics(
    113,
    [
        (
            t("Timing", "Synchronisation"),
            t("Proof on the fixed route", "Preuve sur le trajet fixe"),
            G,
        ),
        (t("Recovery", "Récupération"), t("Open question", "Question ouverte"), O),
        (
            t("Second loop", "Deuxième tour"),
            t("Outside the evaluation", "Hors évaluation"),
            P,
        ),
    ],
    49,
)
f.finish()


camera = json.loads((root / "camera.json").read_text())
f = Fig("camera", 245)
f.frame(0, 1, "ready", 106)
f.panel(
    114,
    1,
    355.5,
    92,
    "A",
    t(
        "From a color buffer to one input plane",
        "Du tampon couleur à une couche d’entrée",
    ),
    B,
)
for i, (size, unit) in enumerate(
    [
        ("256 × 224", t("RGB frame", "Image RVB")),
        ("256 × 224", t("Grayscale", "Niveaux de gris")),
        ("84 × 84", t("Bilinear resize", "Filtre bilinéaire")),
    ]
):
    x = 124 + i * 118
    f.rect(x, 35, 99, 48, WL)
    f.text(x + 49, 55, size, 12, B[2], True)
    f.text(x + 49, 71, unit, 9.5, I)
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
        t("First frame", "Image initiale")
        if j == 0
        else str(camera["changed"][j - 1]) + t(" values changed", " valeurs modifiées")
    )
    f.text(x + 55, 229, t("Frame ", "Image ") + str(1133 + j), 9.5, I, True)
    f.text(x + 55, 241, delta, 9.4, S, maxw=106)
f.finish()


ap = json.loads((root / "appendix.json").read_text())
f = Fig("fixed-inputs", 214)
f.section(
    13,
    t("A   Same samples, two batch sizes", "A   Mêmes exemples, deux tailles de lot"),
    P,
    t("Median time for five passes", "Durée médiane de cinq passages"),
)
f.table(
    25,
    [
        t("Device", "Matériel"),
        t("Groups of 512", "Groupes de 512"),
        t("One group of 8,192", "Un groupe de 8 192"),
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
    t("Why the number of updates changes", "Pourquoi le nombre de mises à jour change"),
    B,
)
for k in range(16):
    f.rect(12 + 13 * k, 169, 11, 11, B[3], r=1)
f.rect(12, 190, 206, 11, P[3], r=1)
f.text(
    233,
    179,
    t(
        "16 steps per pass    ×    5    =    80 steps",
        "16 mises à jour par passage    ×    5    =    80",
    ),
    10.3,
    B[2],
    True,
    "l",
    226,
)
f.text(
    233,
    200,
    t(
        "1 step per pass      ×    5    =    5 steps",
        "1 mise à jour par passage    ×    5    =    5",
    ),
    10.3,
    P[2],
    True,
    "l",
    226,
)
f.finish()

f = Fig("lineage", 207)
f.section(
    13,
    t("Which actor started which training run?", "Quel acteur a servi au départ ?"),
    P,
    t("Selected branches", "Branches retenues"),
)
for j, (label, sub, C, route, title, subr) in enumerate(
    [
        (
            "230 400" if FR else "230,400",
            t("M2 training decisions", "décisions du M2"),
            B,
            t("First specialist chain", "Première chaîne"),
            t("Stage two reached", "Niveau deux atteint"),
            t("56 + 42 at first", "56 + 42 au départ"),
        ),
        (
            "422 400" if FR else "422,400",
            t("M2 training decisions", "décisions du M2"),
            P,
            t("Timed campaign", "Campagne minutée"),
            t("Two complete routes", "Deux trajets complets"),
            t("50 + 38 at first", "50 + 38 au départ"),
        ),
        (
            "230 400" if FR else "230,400",
            t("M2 training decisions", "décisions du M2"),
            G,
            t("Visual campaign", "Campagne visuelle"),
            t("Ten-stage victory", "Victoire en dix niveaux"),
            t("45 + 28 at first", "45 + 28 au départ"),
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
            t("First loop", "Premier tour")
            if j
            else t("Early milestone", "Premier jalon"),
            142,
        ),
    ]:
        f.rect(x, y, w, 53, C[0], r=5)
        f.text(x + w / 2, y + 22, a, 11, C[2], True, maxw=w - 10)
        f.text(x + w / 2, y + 39, b, 9.8, I, maxw=w - 10)
    for x in (147, 311):
        f.arrow(x, y + 26, x + 14, y + 26, C[3])
f.finish()

f = Fig("one-cycle", 199)
f.panel(
    0.5,
    1,
    469,
    197,
    "A",
    t(
        "One pass through the visual controller",
        "Une décision du joueur à repères visuels",
    ),
    B,
)
rows = [
    (
        "observe(game, previous)",
        t("Build the 112 inputs", "Construire les 112 entrées"),
        B,
    ),
    ("predict(actor, inputs)", t("Compute 15 logits", "Calculer les 15 logits"), P),
    ("pad(pick(logits))", t("Pack the four choices", "Réunir les quatre choix"), P),
    ("game.run(mask, 4, 1)", t("Simulate four frames", "Simuler quatre images"), O),
    (
        "crossed(screen(game), gate)",
        t("Test the current 8 × 8 tile", "Tester la case active de 8 × 8"),
        G,
    ),
    (
        "if passed: index += 1",
        t("Advance only after the trigger", "Avancer si le seuil est franchi"),
        G,
    ),
]
for j, (code, desc, C) in enumerate(rows):
    y = 30 + j * 27
    f.rect(10, y, 449, 23, WL, r=3)
    f.dot(23, y + 11.5, 7.5, C[3])
    f.text(23, y + 14.5, j + 1, 9.4, WL, True)
    f.text(40, y + 15.5, code, 10.6, C[2], True, "l")
    f.text(450, y + 15.5, desc, 10.4, S, False, "r")
f.finish()
