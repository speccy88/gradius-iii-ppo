"""Gradius III (SNES) Gym environment — Phase 1.

Wraps the Snes9x libretro core via the local harness. Pixels only for the
policy; RAM is used for reward/termination only, never as policy input.

Verified facts (see probe scripts in this dir):
- Boot: idle 3000f, START@3050 (title->menu), START@3200 (menu->weapon
  select), A@3400 (select preset), A@3600 (confirm -> Stage 1). Gameplay
  active by frame 4000; start state saved there.
- Score: 3-byte BCD at WRAM 0x01F44, LITTLE-ENDIAN byte order:
  score = bcd([0x1F44]) + 100*bcd([0x1F45]) + 10000*bcd([0x1F46]).
  Run 13 correction: the original big-endian read
  (10000*bcd([0x1F44]) + ...) agreed with the HUD for every score
  < 10000 (outer bytes 0) but misread true 10200 as 201 and true
  10500 as 501 once phase7 broke 10000. Proof: deterministic phase7
  episode, HUD 10200, bytes (00,02,01) at 0x1F44..46 -> LE = 10200.
- Termination: WRAM[0x72] == 2 means the CONTINUE screen (game over).
  (Also 2 on weapon select, but episodes never visit it.)
- Determinism: 2000/2000 frame hashes + WRAM hash identical from the same
  save state; reset via load_state is byte-identical.

Actions: MultiDiscrete([9, 2, 2, 2]):
  [0] movement, 9-way: 0=none, 1=U, 2=UR, 3=R, 4=DR, 5=D, 6=DL, 7=L, 8=UL
  [1] shoot (B button) 0/1
  [2] power-up activate (A button) 0/1 -- A equips the highlighted meter
      slot (verified run 13: A press from cursor=1 clears the cursor and
      erases the MISSILE label, meter [72,26,...] = owned-weapon signature;
      Y press leaves the cursor untouched). Earlier runs mislabelled this
      head "missile" and head [3] "power-up": the wiring was always
      action[2] -> A, action[3] -> Y, only the names were swapped.
  [3] missile fire (Y button) 0/1 -- Y fires missiles (SNES mapping of
      the arcade C button), it does NOT touch the power-up meter.
  Head module names in train_ppo.py (missile_head / powerup_head) are
  kept for checkpoint compatibility; see the note there.
Observation: Box(0, 255, (4, 84, 84), uint8) grayscale frame stack, or
(5, 84, 84) with meter_channel=True: channels 0-3 are the frame stack and
channel 4 is the power-up meter band (y 210..222 of the 256x240 frame)
cropped and stretched to 84x84 with NEAREST resampling, so the tiny
highlighted slot stays legible to the CNN. Still pixels only -- the meter
channel is computed from the frame, never from RAM. Run 12: the run-11
shaping (hold / wasted-Y) never fired because the policy likely cannot
see the meter band (12 rows out of 240 -> ~4 rows of 84) in the plain
frame stack; this gives it a dedicated, salient view of the meter.
With left_crop_channel=True a 6th channel is appended: the left half of
the frame (x 0..128, full height) cropped and stretched to 84x84 with
NEAREST. Run 24: the run-23 saliency probe showed the policy cannot see
the killer enemy in the 84x84 full-frame obs (an ~8-10 px ball becomes
~3 px and fuses with the ship sprite). The ship lives on the left and
killers arrive from the right into that zone, so the left-half crop is
2x finer horizontally (128->84 vs 256->84) exactly where the overlap
happens. Fixed crop, pixels only -- no RAM, no ship tracking: the crop
does not follow the ship, it covers the region where the ship spends
its time (pin x=16, mean_x ~30 in phase7 trajectories).
"""
import os
import sys
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gradius_harness import (
    SnesCore,
    RETRO_DEVICE_ID_JOYPAD_START, RETRO_DEVICE_ID_JOYPAD_A,
    RETRO_DEVICE_ID_JOYPAD_B, RETRO_DEVICE_ID_JOYPAD_Y,
    RETRO_DEVICE_ID_JOYPAD_UP, RETRO_DEVICE_ID_JOYPAD_DOWN,
    RETRO_DEVICE_ID_JOYPAD_LEFT, RETRO_DEVICE_ID_JOYPAD_RIGHT,
)
from PIL import Image

import sys
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_EXT = "dylib" if sys.platform == "darwin" else "so"
CORE_PATH = os.path.join(_ROOT, "vendor", "snes9x", "libretro", "snes9x_libretro." + _EXT)
ROM_PATH = os.getenv("GRADIUS_ROM", os.path.join(_ROOT, "local", "gradius3.smc"))


SCORE_ADDR = 0x01F44
MODE_ADDR = 0x00072

# Power-up meter shaping (validated run 8, formation_hunter.py).
# Meter: dark-pixel count per slot in band y 210..222 (7 slots, 32 px each).
# Baseline (empty meter) = [72,66,63,55,64,11,8]. A slot whose count exceeds
# baseline by >8 is the highlighted cursor. Cursor advance = capsule
# collected (capsules give NO score, so score-only reward is blind to them).
# Activation shaping (run 10): the run-9 policy collects a capsule then
# immediately presses Y, so the cursor never climbs past SPEEDUP (slot 0).
# A Y-activation that consumes the cursor at slot k now earns
# activation_reward * min(k, 4): SPEEDUP 0, MISSILE +1, DOUBLE +2,
# LASER +3, OPTION and beyond +4. Saving capsules for a higher slot
# beats spending each one on SPEEDUP (capsule +1 each still applies).
# Holding shaping (run 11): the activation bonus alone is unreachable by
# exploration -- Y is spammed ~70% of steps, so holding a cursor to
# slot >= 1 requires not pressing Y while collecting a 2nd capsule, a
# conjunction exploration almost never produces. Two dense signals:
# (a) hold_reward per readable step while cursor >= 1 (saving is paid
# continuously, so the policy can discover it incrementally);
# (b) wasted_y_penalty per Y press while the meter is empty (cursor None
# before and after the step): Y with no credit does nothing in-game, so
# spamming it is pure noise that destroys the saving conjunction.
# Y presses are NOT penalised while a cursor is held (they may activate),
# on black-exit frames, or during black intervals (no input accepted).
# CORRECTION run 13: the power-up button is A, not Y (verified: A press
# from cursor=1 clears the cursor and erases the MISSILE label; Y does
# nothing to the meter). In this file "Y" in older comments below means
# the power-up button, i.e. A / action[2]. The shaping code arms on the
# `powerup` argument, which step() now passes as action[2] (A). The
# "wasted Y" penalty is really a wasted power-up (A) penalty; Y itself
# fires missiles and is never penalised. Counter/flag names
# (ep_wasted_y, wasted_y_penalty) are kept for log compatibility.
# Pin shaping (run 21): the deterministic policy dies pinned at the left
# clamp (runs 2, 13, 18) -- measured on the phase7 long rollout
# (measure_pin.py): 44.6% of gameplay at x==16, near-left (x<=24) runs
# up to 185 steps, the final fatal run 185 steps with score flat for the
# last 181 steps and pin 94.8% over the last 200 steps. Epsilon-greedy
# noise (run 20) could NOT break the attractor -- the policy re-pins
# after every sampled deviation. So the reward itself must price
# sustained left-zone camping: each consecutive gameplay step with
# ship_x <= pin_x_max beyond pin_grace consecutive steps earns
# -pin_penalty. Grace 60 steps (~4 s of game time) leaves legitimate
# short stays free; the fatal 185-step run alone would cost
# (185-60) * 0.02 = -2.50, comparable to the death penalty. The zone
# bound (x<=24) instead of x==16 alone prevents gaming by hovering at
# x=17..24. Ship X from RAM 0x20A, reward only, never policy input.
# Black frames freeze the streak (no position to read); a detected
# death resets it (respawn = new life, not continued camping).
METER_BASELINE = np.array([72, 66, 63, 55, 64, 11, 8])
METER_BLACK_MEAN = 2.0
METER_SATURATED_MIN = 150
METER_CURSOR_MIN_DEV = 8
Y_ARM_STEPS = 4
# Ship X in WRAM (run 4, validated: stable 600 frames, clamps 16..224,
# ~1 px/frame; screen x = X_log, y = Y_log - 18). Used for the run-21
# pin shaping and diagnostics ONLY -- never a policy input.
SHIP_X_ADDR = 0x0020A
CINE_FLAG_ADDR = 0x0007D
# Run 29: terminal-cinematic flag. RAM 0x0007D is 0x00 throughout
# gameplay in two independent long rollouts (phase7 det unmasked,
# phase7 masked-no-none) and flips to 0xFF ~135 steps before env
# termination, staying 0xFF through the game-over cinematic (it
# returns to 0x00 after a respawn -- the earlier invisible deaths in
# both rollouts left it at 0x00 at steps 1500/1575). Its neighbour
# 0x7C is NOT clean (takes 0x01 during gameplay 398-1024). Used to
# freeze the pin-streak counter (reward + diagnostic) during the
# cinematic, never as a policy input. 0x7D flips ~43 steps AFTER the
# explosion (run 22: explosion ~1575, flag ~1618), so a short
# burning-ship window still counts -- residual inflation, not zero.


def meter_counts(frame):
    band = np.asarray(frame)[210:222, :, :].astype(int)
    out = []
    for i in range(7):
        x0, x1 = 16 + 32 * i, 16 + 32 * (i + 1)
        inner = band[2:10, x0 + 3:x1 - 3]
        out.append(int((inner.max(axis=2) < 40).sum()))
    return np.array(out)


def cursor_from_meter(meter):
    dev = meter - METER_BASELINE
    i = int(np.argmax(dev))
    return i if dev[i] > METER_CURSOR_MIN_DEV else None

_DPAD = {
    0: (0, 0, 0, 0),
    1: (1, 0, 0, 0),  # U
    2: (1, 0, 0, 1),  # UR
    3: (0, 0, 0, 1),  # R
    4: (0, 1, 0, 1),  # DR
    5: (0, 1, 0, 0),  # D
    6: (0, 1, 1, 0),  # DL
    7: (0, 0, 1, 0),  # L
    8: (1, 0, 1, 0),  # UL
}


def _bcd(b):
    return (b >> 4) * 10 + (b & 0xF)


def read_score(ram):
    return (_bcd(ram[SCORE_ADDR]) + 100 * _bcd(ram[SCORE_ADDR + 1])
            + 10000 * _bcd(ram[SCORE_ADDR + 2]))


class GradiusEnv(gym.Env):
    """Gradius III Stage 1: shoot, survive, score."""

    def __init__(self, max_steps=1500, frame_skip=4, verbose=False,
                 shaping=True, capsule_reward=1.0, death_penalty=2.0,
                 activation_reward=1.0, hold_reward=0.02,
                 wasted_y_penalty=0.02, meter_channel=False,
                 pin_penalty=0.02, pin_grace=60, pin_x_max=24,
                 pin_x_min=216, left_crop_channel=False):
        super().__init__()
        self.max_steps = max_steps
        self.frame_skip = frame_skip
        self.verbose = verbose
        self._shaping = shaping
        self._capsule_reward = capsule_reward
        self._death_penalty = death_penalty
        self._activation_reward = activation_reward
        self._hold_reward = hold_reward
        self._wasted_y_penalty = wasted_y_penalty
        self._meter_channel = meter_channel
        self._left_crop_channel = left_crop_channel
        self._pin_penalty = pin_penalty
        self._pin_grace = pin_grace
        self._pin_x_max = pin_x_max
        self._pin_x_min = pin_x_min
        # Run 35 (Phase 29): symmetric right pin zone. Ship-x clamps are
        # 16..224 (run 4), so x >= 216 mirrors the left zone x <= 24
        # (8 px in from each clamp). The fresh lineage dies pinned
        # top-right (run 34); the left-only pin work never saw it.
        self.core = SnesCore(CORE_PATH, ROM_PATH, verbose=verbose)
        self._boot()
        self._start_state = self.core.save_state()
        assert self._start_state is not None, "save_state failed"

        self.action_space = spaces.MultiDiscrete([9, 2, 2, 2])
        n_ch = 4 + (1 if meter_channel else 0) + (1 if left_crop_channel else 0)
        self.observation_space = spaces.Box(0, 255, (n_ch, 84, 84), dtype=np.uint8)
        self._frame_history = deque(maxlen=4)
        self._steps = 0
        self._prev_score = 0
        self._score = 0
        self._last_frame_rgb = None
        # shaping state (RAM/pixels used for reward only, never policy input)
        self._prev_cursor = None
        self._y_armed = 0
        self._in_black = False
        self._gameplay_since_black = 0
        self._none_streak = 0
        self._ep_capsules = 0
        self._ep_deaths = 0
        self._ep_activations = 0
        self._ep_activations_by_slot = [0] * 7
        self._ep_max_cursor = -1
        self._ep_hold_steps = 0
        self._ep_wasted_y = 0
        self._pin_streak = 0
        self._pin_side = None  # 'left' / 'right' / None: which clamp the streak is at (run 35)
        self._ep_pin_steps = 0
        self._ep_max_pin_streak = 0

    def _boot(self):
        """Scripted boot to gameplay; ends at frame 4000 (ship spawned)."""
        presses = {
            3050: RETRO_DEVICE_ID_JOYPAD_START,
            3200: RETRO_DEVICE_ID_JOYPAD_START,
            3400: RETRO_DEVICE_ID_JOYPAD_A,
            3600: RETRO_DEVICE_ID_JOYPAD_A,
        }
        releases = {f + 10: b for f, b in presses.items()}
        for i in range(1, 4001):
            if i in presses:
                self.core.set_joypad(0, presses[i], 1)
            if i in releases:
                self.core.set_joypad(0, releases[i], 0)
            self.core.step()
        self.core.clear_inputs()

    def _get_frame_gray84(self):
        frame = self.core.get_frame_rgb()
        if frame is None:
            return np.zeros((84, 84), dtype=np.uint8)
        self._last_frame_rgb = frame
        img = Image.fromarray(frame).convert("L").resize((84, 84), Image.BILINEAR)
        return np.array(img, dtype=np.uint8)

    def _get_meter84(self):
        """Meter band (y 210..222) cropped and stretched to 84x84.

        Pixels only: computed from the last RGB frame. NEAREST resampling
        keeps the highlighted slot's edges sharp instead of blurring them
        into the background the way the 84x84 full-frame downscale does.
        """
        if self._last_frame_rgb is None:
            return np.zeros((84, 84), dtype=np.uint8)
        band = Image.fromarray(self._last_frame_rgb[210:222, :, :]).convert("L")
        return np.array(band.resize((84, 84), Image.NEAREST), dtype=np.uint8)

    def _get_leftcrop84(self):
        """Left half of the frame (x 0..128, full height) stretched to 84x84.

        Pixels only, fixed crop -- no RAM, no ship tracking. Same pattern
        as _get_meter84 (run 12): NEAREST resampling keeps small sprites
        sharp. The killer enemy overlaps the ship at x~16, i.e. deep
        inside this crop, at ~2x the horizontal resolution of the
        full-frame channel.
        """
        if self._last_frame_rgb is None:
            return np.zeros((84, 84), dtype=np.uint8)
        crop = Image.fromarray(self._last_frame_rgb[:, 0:128, :]).convert("L")
        return np.array(crop.resize((84, 84), Image.NEAREST), dtype=np.uint8)

    def _get_obs(self):
        while len(self._frame_history) < 4:
            self._frame_history.append(self._get_frame_gray84())
        frames = list(self._frame_history)
        if self._meter_channel:
            frames.append(self._get_meter84())
        if self._left_crop_channel:
            frames.append(self._get_leftcrop84())
        return np.stack(frames, axis=0)

    def _read_state(self):
        ram = self.core.get_ram()
        return read_score(ram), ram[MODE_ADDR] == 2, int(ram[SHIP_X_ADDR])

    def _read_cinematic(self):
        """True while the terminal game-over cinematic is playing.

        RAM 0x7D == 0xFF (run 29 probe). Reward/diagnostic only.
        """
        return self.core.get_ram()[CINE_FLAG_ADDR] == 0xFF

    def action_mask(self, forbid_none=False, symmetric=False):
        """Run-27 training-time action mask (forçage, not a policy input).

        When the ship has been pinned in the left zone (ship_x <=
        pin_x_max) for more than pin_grace consecutive gameplay steps,
        forbid the moves with a left or down component (D/DL/L/UL):
        the only admissible moves are none/U/UR/R/DR, i.e. climb out of
        the corner or hold still. The mask is derived from the
        reward-side pin streak (RAM ship_x), exactly like the run-21 pin
        shaping; it never enters the observation. Masking in training
        forces the policy to EXPERIENCE unpinned states (epsilon noise,
        run 20, re-pins after every deviation; the pin tax, run 21, is
        paid, not avoided). Eval without the mask tests whether the
        policy internalised the escape; eval with the mask tests
        whether the constraint itself extends survival.
        Run 28: forbid_none=True ALSO forbids move 0 (none) while the
        mask is active, closing the passive-squat loophole suspected
        in run 27 -- but run 28 showed that loophole did not exist:
        the 215 streak was the game-over cinematic, not a squat
        (run 29: frozen by the 0x7D cinematic flag). Admissible moves
        then are only U/UR/R/DR: a real move, up and/or right, out of
        the corner.
        Run 35 (Phase 29): symmetric=True ALSO masks the right clamp
        (revised 31 -- the left-only mask never saw the fresh lineage
        dying pinned top-right, run 34). When the streak is at the
        right zone (ship_x >= pin_x_min), forbid the EXACT MIRROR set
        (U/UR/R/DR = moves with a rightward component, plus pure U),
        leaving none/D/DL/L/UL: a real move down and/or left, out of
        the corner. With symmetric=False the behaviour is exactly the
        run-27/28 left-only mask (right pin -> no mask).
        Returns the tuple of forbidden move indices, or () inactive.
        """
        if self._shaping and self._pin_streak > self._pin_grace:
            if self._pin_side == "right":
                if not symmetric:
                    return ()
                return (0, 1, 2, 3, 4) if forbid_none else (1, 2, 3, 4)
            return (0, 5, 6, 7, 8) if forbid_none else (5, 6, 7, 8)
        return ()

    def reset(self, seed=None, options=None):
        # Run 37 (Phase 31): curriculum start. options may carry
        # "start_state" (core save-state bytes, default: boot state) and
        # "warmup_actions" (the exact actions that led from that state
        # to the curriculum start point). Warmup replays through step(),
        # so the 4-frame history and every stateful reward tracker
        # (_prev_score, _prev_cursor, pin streak, black-state, Y-arm)
        # are exactly what the original rollout had at the start point --
        # a reset that merely loaded the state would leave the frame
        # history as 4 copies of one frame (ship apparently stationary)
        # and the trackers at boot values (spurious capsule/death
        # events on the first real steps). After warmup, only the
        # episode budget and per-episode counters are zeroed; the
        # stateful trackers keep their warmed-up values so the first
        # real step is rewarded exactly as the original rollout's next
        # step was. Warmup rewards are discarded.
        super().reset(seed=seed)
        options = options or {}
        start_state = options.get("start_state", None)
        self.core.load_state(start_state if start_state is not None
                             else self._start_state)
        self.core.clear_inputs()
        self._frame_history.clear()
        for _ in range(4):
            self._frame_history.append(self._get_frame_gray84())
        self._steps = 0
        self._prev_score, _, _ = self._read_state()
        self._score = self._prev_score
        self._prev_cursor = None
        self._y_armed = 0
        self._in_black = False
        self._gameplay_since_black = 0
        self._none_streak = 0
        self._ep_capsules = 0
        self._ep_deaths = 0
        self._ep_activations = 0
        self._ep_activations_by_slot = [0] * 7
        self._ep_max_cursor = -1
        self._ep_hold_steps = 0
        self._ep_wasted_y = 0
        self._pin_streak = 0
        self._pin_side = None
        self._ep_pin_steps = 0
        self._ep_max_pin_streak = 0
        obs = self._get_obs()
        warmup = options.get("warmup_actions", None)
        if warmup:
            for a in warmup:
                obs, _, term, trunc, _ = self.step(a)
                assert not (term or trunc), "warmup hit termination"
            # Curriculum episode starts here: fresh step budget and
            # per-episode counters, stateful trackers kept warm.
            self._steps = 0
            self._ep_capsules = 0
            self._ep_deaths = 0
            self._ep_activations = 0
            self._ep_activations_by_slot = [0] * 7
            self._ep_max_cursor = -1
            self._ep_hold_steps = 0
            self._ep_wasted_y = 0
            self._ep_pin_steps = 0
            self._ep_max_pin_streak = 0
        return obs, {}

    def _shaping_step(self, powerup):
        """Capsule/death/activation/hold/wasted-Y shaping from the meter.
        Returns (reward, n_caps, n_deaths, n_acts).

        Runs on the post-step frame. Black frames are skipped (cursor state
        is frozen across them); a cursor drop after a black interval with
        no armed Y press counts as a death.
        """
        shaping, n_caps, n_deaths, n_acts = 0.0, 0, 0, 0
        n_hold, n_wasted_y = 0, 0
        if not self._shaping or self._last_frame_rgb is None:
            return shaping, n_caps, n_deaths, n_acts
        frame = self._last_frame_rgb
        # A frame is unreadable (black / transition / game-over screen) if
        # it is near-black overall OR its whole meter band is dark. The
        # second case matters: the game-over frame has mean 3.63 (above
        # the black threshold) but meter counts [208 x7] -> a bogus
        # cursor 6. A real highlight lifts ONE slot; saturation lifts all.
        mean = float(frame.mean())
        counts = meter_counts(frame) if mean >= METER_BLACK_MEAN else None
        if mean < METER_BLACK_MEAN or (counts is not None and counts.min() > METER_SATURATED_MIN):
            if not self._in_black:
                # Entering a black interval (transition / START screen):
                # a Y press from before the interval cannot explain a
                # cursor drop observed after it -- that drop is a death.
                # Clear the Y-arming, otherwise every death is
                # misattributed to activation (Y is pressed ~50% of steps).
                self._y_armed = 0
            self._in_black = True
            return shaping, n_caps, n_deaths, n_acts
        # Gameplay frame. A drop observed on the first frame after a black
        # interval is a death, never a Y activation: the Y press on that
        # frame acts on the post-respawn meter, not the pre-black one.
        # So do not arm on the exit frame, and treat drops within 2
        # gameplay frames of a black exit as deaths even if Y was armed
        # (covers a flicker misread on the exit frame itself).
        exiting_black = self._in_black
        self._in_black = False
        if exiting_black:
            self._gameplay_since_black = 0
        self._gameplay_since_black += 1
        # Arm Y *before* reading the cursor: a Y press with a highlighted
        # cursor may already have reset the meter this step -- except on
        # the black-exit frame (see above).
        if powerup and self._prev_cursor is not None and not exiting_black:
            self._y_armed = Y_ARM_STEPS
        cursor = cursor_from_meter(counts)
        # Holding shaping (run 11): +hold_reward per readable step while
        # the cursor sits at slot >= 1 (i.e. >= 2 capsules banked). Slot 0
        # (one SPEEDUP credit) earns nothing -- holding must mean saving.
        if cursor is not None and cursor >= 1:
            shaping += self._hold_reward
            n_hold += 1
        if cursor is not None and self._prev_cursor is not None:
            if cursor > self._prev_cursor:
                n = min(cursor - self._prev_cursor, 2)
                shaping += self._capsule_reward * n
                n_caps += n
            elif cursor < self._prev_cursor and (
                    self._y_armed <= 0 or self._gameplay_since_black <= 2):
                shaping -= self._death_penalty
                n_deaths += 1
            self._none_streak = 0
            self._prev_cursor = cursor
            self._ep_max_cursor = max(self._ep_max_cursor, cursor)
        elif cursor is not None and self._prev_cursor is None:
            # First highlight. After a black interval this is a respawn
            # credit, not a pickup: no reward.
            if not exiting_black:
                shaping += self._capsule_reward
                n_caps += 1
            self._none_streak = 0
            self._prev_cursor = cursor
            self._ep_max_cursor = max(self._ep_max_cursor, cursor)
        else:
            # cursor None: meter empty (activation consumed it, or no
            # credit yet). Require 2 consecutive Nones before accepting,
            # so a single misread frame can't fake a drop + re-pickup.
            # A None transition while a Y press is armed (and not just
            # after a black interval) is a genuine activation: reward it
            # by the slot consumed, graded so saving beats SPEEDUP spam.
            # Wasted-Y (run 11): a Y press while the meter was already
            # empty (prev None) and still is, on a steady gameplay frame,
            # does nothing in-game -- small penalty to break Y spam. Not
            # charged while an activation is still resolving (prev not
            # None), on the black-exit frame, or on the first gameplay
            # frame after reset (gameplay_since_black == 1 covers both).
            if (self._prev_cursor is None and powerup
                    and self._gameplay_since_black > 1):
                shaping -= self._wasted_y_penalty
                n_wasted_y += 1
            self._none_streak += 1
            if self._none_streak >= 2:
                if (self._prev_cursor is not None and self._y_armed > 0
                        and self._gameplay_since_black > 2):
                    slot = self._prev_cursor
                    shaping += self._activation_reward * min(slot, 4)
                    n_acts += 1
                    self._ep_activations_by_slot[slot] += 1
                self._prev_cursor = None
        if self._y_armed > 0:
            self._y_armed -= 1
        self._ep_capsules += n_caps
        self._ep_deaths += n_deaths
        self._ep_activations += n_acts
        self._ep_hold_steps += n_hold
        self._ep_wasted_y += n_wasted_y
        return shaping, n_caps, n_deaths, n_acts

    def step(self, action):
        # action[2] drives the A button = power-up activate; action[3]
        # drives the Y button = missile fire (run 13: A/Y were mislabelled
        # in earlier runs, but the wiring action[2] -> A, action[3] -> Y
        # is unchanged, so old checkpoints behave identically at load).
        # The shaping below therefore arms on action[2] (A), the true
        # power-up button, and the wasted-press penalty now hits wasted
        # A presses, not missile fire.
        move, shoot, powerup, missile = (int(action[0]), int(action[1]),
                                         int(action[2]), int(action[3]))
        up, down, left, right = _DPAD.get(move, (0, 0, 0, 0))
        self.core.set_joypad(0, RETRO_DEVICE_ID_JOYPAD_UP, up)
        self.core.set_joypad(0, RETRO_DEVICE_ID_JOYPAD_DOWN, down)
        self.core.set_joypad(0, RETRO_DEVICE_ID_JOYPAD_LEFT, left)
        self.core.set_joypad(0, RETRO_DEVICE_ID_JOYPAD_RIGHT, right)
        self.core.set_joypad(0, RETRO_DEVICE_ID_JOYPAD_B, shoot)
        self.core.set_joypad(0, RETRO_DEVICE_ID_JOYPAD_A, powerup)
        self.core.set_joypad(0, RETRO_DEVICE_ID_JOYPAD_Y, missile)
        for _ in range(self.frame_skip):
            self.core.step()
            self._frame_history.append(self._get_frame_gray84())
        self._steps += 1

        score, game_over, ship_x = self._read_state()
        reward = (score - self._prev_score) / 100.0
        shaping, n_caps, n_deaths, n_acts = self._shaping_step(powerup)
        reward += shaping
        # Pin shaping (run 21): -pin_penalty per consecutive gameplay
        # step with ship_x <= pin_x_max beyond pin_grace. A detected
        # death resets the streak (respawn = new life). Black frames
        # freeze it; x==0 (ship sprite gone) is not a position.
        # Run 29: the terminal game-over cinematic ALSO freezes it --
        # the burning ship sits at x==16 for ~135 steps while the
        # cinematic plays, which inflated max_pin_streak to 215 in
        # run 28 (gameplay value ~100). Freeze, don't reset: the
        # pre-cinematic gameplay streak is the honest metric.
        if self._shaping:
            if n_deaths > 0:
                self._pin_streak = 0
                self._pin_side = None
            if not self._in_black and ship_x != 0 and not self._read_cinematic():
                # Run 35: symmetric pin zones. The streak counts
                # consecutive gameplay steps in EITHER clamp zone
                # (left x <= pin_x_max, right x >= pin_x_min); the
                # middle resets it. The pin tax therefore now applies
                # to right-corner camping too (revised 31); in eval
                # the reward is computed but not used for learning.
                if ship_x <= self._pin_x_max:
                    self._pin_side = "left"
                    self._pin_streak += 1
                elif ship_x >= self._pin_x_min:
                    self._pin_side = "right"
                    self._pin_streak += 1
                else:
                    self._pin_streak = 0
                    self._pin_side = None
                if self._pin_streak > 0 and self._pin_side is not None:
                    self._ep_max_pin_streak = max(self._ep_max_pin_streak,
                                                  self._pin_streak)
                    if self._pin_streak > self._pin_grace:
                        reward -= self._pin_penalty
                        self._ep_pin_steps += 1
        self._prev_score = score
        self._score = score

        terminated = bool(game_over)
        truncated = self._steps >= self.max_steps
        info = {"score": score, "steps": self._steps, "game_over": terminated,
                "shaping": shaping, "capsule_event": n_caps,
                "death_event": n_deaths, "activation_event": n_acts,
                "ep_capsules": self._ep_capsules,
                "ep_deaths": self._ep_deaths,
                "ep_activations": self._ep_activations,
                "ep_activations_by_slot": list(self._ep_activations_by_slot),
                "ep_max_cursor": self._ep_max_cursor,
                "ep_hold_steps": self._ep_hold_steps,
                "ep_wasted_y": self._ep_wasted_y,
                "ep_pin_steps": self._ep_pin_steps,
                "ep_max_pin_streak": self._ep_max_pin_streak}
        return self._get_obs(), reward, terminated, truncated, info

    def close(self):
        self.core.close()


if __name__ == "__main__":
    env = GradiusEnv(max_steps=200)
    obs, _ = env.reset()
    print(f"obs {obs.shape} {obs.dtype}, start score {env._score}")
    total = 0.0
    for i in range(200):
        a = env.action_space.sample()
        obs, r, term, trunc, info = env.step(a)
        total += r
        if term or trunc:
            print(f"step {i}: term={term} trunc={trunc} score={info['score']} total_reward={total:.2f}")
            break
    env.close()
    print("Gradius env works")
