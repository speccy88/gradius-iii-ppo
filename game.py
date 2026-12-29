"""Gradius III. Core settings, 4000-frame start and little endian score from the supplied project."""

import ctypes as c
import hashlib
import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
ROM = ROOT / "supplied/gradius-rl/roms/gradius3.smc"
if not ROM.exists():
    ROM = ROOT / "local/gradius3.smc"
ROM = Path(os.getenv("GRADIUS_ROM", ROM))
HASH = "ff91f399f55054062597553cca6bbde9c35989148a5ef21496a5e79963879e91"
CORE = ROOT / (
    "vendor/snes9x/libretro/snes9x_libretro."
    + ("dylib" if sys.platform == "darwin" else "so")
)
B, Y, SELECT, START, UP, DOWN, LEFT, RIGHT, A, X, L, R = [1 << i for i in range(12)]
DIR = (0, UP, UP | RIGHT, RIGHT, RIGHT | DOWN, DOWN, DOWN | LEFT, LEFT, LEFT | UP)


def bcd(x):
    return int(x) // 16 * 10 + int(x) % 16


def score(m):
    return bcd(m[0x1F44]) + 100 * bcd(m[0x1F45]) + 10000 * bcd(m[0x1F46])


class Game:
    """One core per process. No write interface to game RAM."""

    def __init__(self, boot=True, render=0, delay=0):
        self.rom = ROM.read_bytes()
        if hashlib.sha256(self.rom).hexdigest() != HASH:
            raise ValueError("Unexpected ROM")
        self.core = lib = c.CDLL(str(CORE), mode=c.RTLD_GLOBAL)
        self.bridge = g = c.CDLL(str(ROOT / "bridge.so"))
        g.start.argtypes = [c.c_char_p, c.c_char_p, c.c_size_t]
        g.start.restype = c.POINTER(c.c_uint8)
        g.run.argtypes = [c.c_int] * 3
        g.run.restype = None
        g.screen.argtypes = [c.c_void_p]
        g.screen.restype = c.c_bool
        for f in [lib.retro_serialize, lib.retro_unserialize]:
            f.argtypes = [c.c_void_p, c.c_size_t]
            f.restype = c.c_bool
        ram = g.start(os.fsencode(ROM), self.rom, len(self.rom))
        if not ram:
            raise RuntimeError("Core init failed")
        self.mem = np.ctypeslib.as_array(ram, shape=(131072,))
        self.mem.flags.writeable = False
        self.r = memoryview(self.mem)
        self.size = lib.retro_serialize_size()
        self.render = render
        self.run = g.run
        if boot:
            self.boot(delay)

    def step(self, mask, frames=4, render=None):
        self.run(mask, frames, self.render if render is None else render)

    def boot(self, delay=0, capture=None):
        presented = 0

        def advance(mask, count, last=False):
            nonlocal presented
            if capture is None:
                self.step(mask, count, max(1, self.render) if last else None)
                return
            for _ in range(count):
                self.run(mask, 1, 2)
                presented += 1
                capture(presented, self, mask)

        f = 0
        for t, key in [(3050, START), (3200, START), (3400, A), (3600 + delay, A)]:
            advance(0, t - 1 - f)
            advance(key, 10)
            f = t + 9
        advance(0, 4000 + delay - f, True)
        if not self.r[0x20A] or score(self.r):
            raise RuntimeError("Boot mismatch")

    def rgb(self):
        arr = np.empty((224, 256), np.uint16)
        if not self.bridge.screen(arr.ctypes.data):
            raise RuntimeError("Render a frame before rgb()")
        return np.stack(
            [
                (arr >> 11) * 255 // 31,
                ((arr >> 5) & 63) * 255 // 63,
                (arr & 31) * 255 // 31,
            ],
            axis=2,
        ).astype(np.uint8)

    def save(self):
        data = c.create_string_buffer(self.size)
        if not self.core.retro_serialize(data, self.size):
            raise RuntimeError("Serialize failed")
        return data.raw

    def load(self, data):
        if len(data) != self.size or not self.core.retro_unserialize(data, self.size):
            raise RuntimeError("Restore failed")

    def close(self):
        self.core.retro_unload_game()
        self.core.retro_deinit()


def observe(g, previous=0):
    v = np.empty(112, np.float32)
    if not hasattr(g, "_observe"):
        g._observe = g.bridge.observe
        g._observe.argtypes = [c.c_void_p, c.c_void_p, c.c_int]
        g._observe.restype = None
    g._observe(g.mem.ctypes.data, v.ctypes.data, previous)
    return v


def died(r):
    return r[0x202] == 2 and r[0x203] == 128


def ship(r):
    return (r[0x20A], r[0x20E])


def hud(r):
    return [r[a] for a in range(0xB0, 0xC6, 2)]


def progress_mark(r):
    # Retain raw values: unusual transitions and endings need visual verification.
    return dict(
        stage_index=r[0x86],
        loop_byte=r[0x88],
        scene=r[0x96],
        wave=r[0x9C],
        mode=r[0x70],
        spare=r[0x7C],
    )


def game_over(r):
    # Status 2 is also used during a natural secret-zone transition (mode 16).
    # A continue screen after loss of the last life has mode 10 and no reserves.
    return r[0x70] == 10 and r[0x72] == 2 and r[0x7C] == 255
