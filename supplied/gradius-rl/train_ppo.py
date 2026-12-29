"""PPO trainer for Gradius III Stage 1 (Phase 1).

CNN policy with 4 categorical heads for MultiDiscrete([9,2,2,2]):
move(9) / shoot-B(2) / powerup-A(2) / missile-Y(2).
Run 13: the power-up button is A (action[2]), missiles are Y (action[3]).
Head module names (missile_head drives action[2], powerup_head drives
action[3]) are misnomers kept for checkpoint compatibility -- do NOT
rename them, old checkpoints would fail to load.
Single-threaded deterministic eval (torch.set_num_threads(1)).
Reward = score_delta / 100 from RAM; pixels only for the policy.
"""
import argparse
import os
import time

import numpy as np
import torch

torch.set_num_threads(1)
import torch.nn as nn
import torch.nn.functional as F

from gradius_gym import GradiusEnv


class GradiusPolicy(nn.Module):
    def __init__(self, in_channels=4):
        super().__init__()
        self.in_channels = in_channels
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, 8, 4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            cnn_out = self.cnn(torch.zeros(1, in_channels, 84, 84)).shape[1]
        self.shared = nn.Sequential(nn.Linear(cnn_out, 512), nn.ReLU())
        self.move_head = nn.Linear(512, 9)
        # NB run 13: missile_head drives action[2] = A = power-up equip;
        # powerup_head drives action[3] = Y = missile fire. Names are
        # backwards, kept for checkpoint compatibility.
        self.shoot_head = nn.Linear(512, 2)
        self.missile_head = nn.Linear(512, 2)
        self.powerup_head = nn.Linear(512, 2)
        self.value_head = nn.Linear(512, 1)

    def forward(self, pixels):
        x = self.cnn(pixels.float() / 255.0)
        x = self.shared(x)
        return (self.move_head(x), self.shoot_head(x),
                self.missile_head(x), self.powerup_head(x),
                self.value_head(x).squeeze(-1))

    def act(self, pixels, deterministic=False):
        with torch.no_grad():
            lm, ls, lmi, lp, v = self.forward(pixels)
        dists = [torch.distributions.Categorical(logits=l) for l in (lm, ls, lmi, lp)]
        if deterministic:
            acts = [d.probs.argmax(dim=-1) for d in dists]
        else:
            acts = [d.sample() for d in dists]
        logp = sum(d.log_prob(a) for d, a in zip(dists, acts))
        return [int(a.item()) for a in acts], logp.item(), v.item(), dists


def load_init_compat(policy, path, aux_init="zero"):
    """Load a checkpoint, padding conv1 if the new policy has extra input
    channels (e.g. the meter channel, run 12; the crop channel, run 24).
    aux_init="zero" (default): new channel weights are zero -- preserves the
    old policy's behaviour exactly at load time, but runs 12/18/24/25
    showed aux channels then stay ~20-50x smaller than the frame channels
    after 30k steps and behaviourally dead (crop occlusion KL ~ 0).
    aux_init="copy" (run 26): new channel weights = mean of the old
    channels' conv1 weights, per output filter -- the new channel is live
    at load (it sees a differently-rescaled view of the same scene, so its
    contribution is real signal, not a duplicate), giving training a
    non-zero gradient to grow or shrink it from."""
    sd = torch.load(path, map_location="cpu")
    old_w = sd["cnn.0.weight"]
    new_w = policy.cnn[0].weight
    if old_w.shape != new_w.shape:
        assert old_w.shape[0] == new_w.shape[0] and old_w.shape[2:] == new_w.shape[2:], \
            f"incompatible conv1 shapes {old_w.shape} vs {tuple(new_w.shape)}"
        padded = torch.zeros_like(new_w)
        padded[:, :old_w.shape[1]] = old_w
        if aux_init == "copy":
            n_new = new_w.shape[1] - old_w.shape[1]
            mean_old = old_w.mean(dim=1, keepdim=True)  # (out, 1, kh, kw)
            padded[:, old_w.shape[1]:] = mean_old.expand(-1, n_new, -1, -1)
            print(f"load_init_compat: padded conv1 {tuple(old_w.shape)} -> "
                  f"{tuple(new_w.shape)} with COPY init (new channel = mean "
                  f"of old channels, absmean {float(mean_old.abs().mean()):.5f})")
        elif aux_init == "zero":
            print(f"load_init_compat: padded conv1 {tuple(old_w.shape)} -> "
                  f"{tuple(new_w.shape)} with zeros (new channel inert at load)")
        else:
            raise ValueError(f"unknown aux_init {aux_init!r}")
        sd["cnn.0.weight"] = padded
    policy.load_state_dict(sd)


def act_masked(policy, pixels, forbidden=(), deterministic=False):
    """Sample/argmax one action, optionally masking forbidden MOVE indices.

    Masked sampling: forbidden move logits are set to -1e9 before the
    softmax, and the log-prob is taken from the MASKED distribution, so
    the PPO update stays correct for the action actually taken. With an
    empty mask this is exactly policy.act(). Used by the run-27 pin
    mask (train_ppo --mask-pin) and by evaluate() / eval scripts.
    """
    with torch.no_grad():
        lm, ls, lmi, lp, v = policy.forward(pixels)
    if forbidden:
        lm = lm.clone()
        lm[..., list(forbidden)] = -1e9
    dists = [torch.distributions.Categorical(logits=l) for l in (lm, ls, lmi, lp)]
    if deterministic:
        acts = [d.probs.argmax(dim=-1) for d in dists]
    else:
        acts = [d.sample() for d in dists]
    logp = sum(d.log_prob(a) for d, a in zip(dists, acts))
    return [int(a.item()) for a in acts], logp.item(), v.item(), dists


def evaluate(policy, episodes, max_steps, record_path=None, seed=0,
             meter_channel=False, left_crop_channel=False, mask_pin=False,
             mask_no_none=False, mask_symmetric=False):
    """Deterministic eval (argmax). Optionally records one episode to mp4."""
    scores, steps_list = [], []
    for ep in range(episodes):
        env = GradiusEnv(max_steps=max_steps, meter_channel=meter_channel,
                         left_crop_channel=left_crop_channel)
        obs, _ = env.reset(seed=seed)
        done = False
        frames = []
        while not done:
            p = torch.tensor(obs[None], dtype=torch.uint8)
            forbidden = env.action_mask(forbid_none=mask_no_none,
                                        symmetric=mask_symmetric) if mask_pin else ()
            act, _, _, _ = act_masked(policy, p, forbidden, deterministic=True)
            obs, r, term, trunc, info = env.step(act)
            done = term or trunc
            if record_path is not None and ep == 0:
                frames.append(env.core.get_frame_rgb())
        scores.append(info["score"])
        steps_list.append(info["steps"])
        print(f"eval ep {ep}: score={info['score']} steps={info['steps']} game_over={term} "
              f"capsules={info['ep_capsules']} deaths={info['ep_deaths']} "
              f"activations={info['ep_activations']} by_slot={info['ep_activations_by_slot']} "
              f"max_cursor={info['ep_max_cursor']} hold_steps={info['ep_hold_steps']} "
              f"wasted_y={info['ep_wasted_y']} pin_steps={info['ep_pin_steps']} "
              f"max_pin_streak={info['ep_max_pin_streak']}")
        env.close()
        if record_path is not None and ep == 0 and frames:
            _save_mp4(frames, record_path)
            print(f"recorded {len(frames)} frames -> {record_path}")
    return scores, steps_list


def load_curriculum(args):
    """Run 38 (Phase 32): load the curriculum start state + warmup actions
    captured in run 37 (evidence/curriculum/). Returns (state_bytes,
    warmup_actions) or None when --curriculum-frac is 0."""
    if args.curriculum_frac <= 0:
        return None
    with open(args.curriculum_state, "rb") as f:
        state = f.read()
    rollout = np.load(args.curriculum_rollout)
    acts = rollout["actions"][args.curriculum_start:
                              args.curriculum_start + args.curriculum_warmup]
    warmup = [[int(a) for a in row] for row in acts]
    print(f"curriculum: state={args.curriculum_state} ({len(state)} bytes), "
          f"warmup={len(warmup)} actions from step {args.curriculum_start}, "
          f"frac={args.curriculum_frac}")
    return (state, warmup)


def curriculum_reset(env, curric, frac):
    """Reset the env, starting a curriculum episode with probability frac.

    Returns (obs, is_curric, start_score). For curriculum episodes
    start_score is the warmed-up score (e.g. 9600 at state_1397), so
    training stats / best selection must use score - start_score, not
    the absolute score -- otherwise curriculum episodes (absolute ~9600+)
    would dominate best.pt selection. Warmup steps are reset overhead,
    not counted as training steps."""
    if curric is not None and np.random.rand() < frac:
        state, warmup = curric
        obs, _ = env.reset(options={"start_state": state,
                                    "warmup_actions": warmup})
        return obs, True, int(env._score)
    obs, _ = env.reset()
    return obs, False, 0


def _save_mp4(frames, path):
    """Save RGB frames as 15 fps mp4 (1 frame per env step = 4 game frames)."""
    import subprocess
    import tempfile
    import os as _os
    from PIL import Image
    with tempfile.TemporaryDirectory() as td:
        for i, f in enumerate(frames):
            Image.fromarray(f).save(_os.path.join(td, f"f{i:05d}.png"))
        cmd = ["ffmpeg", "-y", "-v", "error", "-framerate", "15",
               "-i", _os.path.join(td, "f%05d.png"),
               "-c:v", "libx264", "-pix_fmt", "yuv420p", path]
        subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--save", default="checkpoints/phase1")
    ap.add_argument("--max-steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="checkpoint to initialize weights from")
    ap.add_argument("--eval-video", default="evidence/phase1_eval_ep0.mp4")
    ap.add_argument("--shaping", type=int, default=1,
                    help="1 = capsule (+1) / death (-2) shaping from the meter")
    ap.add_argument("--capsule-reward", type=float, default=1.0)
    ap.add_argument("--death-penalty", type=float, default=2.0)
    ap.add_argument("--activation-reward", type=float, default=1.0,
                    help="per-slot activation bonus x min(slot,4); slot 0 (SPEEDUP) = 0")
    ap.add_argument("--hold-reward", type=float, default=0.02,
                    help="per-step bonus while cursor >= 1 (saving >= 2 capsules)")
    ap.add_argument("--wasted-y-penalty", type=float, default=0.02,
                    help="penalty per Y press while meter empty (cursor None)")
    ap.add_argument("--pin-penalty", type=float, default=0.02,
                    help="run 21: penalty per consecutive gameplay step with "
                    "ship_x <= pin_x_max beyond pin_grace (left-zone camping)")
    ap.add_argument("--pin-grace", type=int, default=60,
                    help="run 21: free consecutive left-zone steps before "
                    "the pin penalty starts")
    ap.add_argument("--pin-x-max", type=int, default=24,
                    help="run 21: left-zone bound for the pin penalty "
                    "(ship_x <= this counts as pinned)")
    ap.add_argument("--meter-channel", type=int, default=0,
                    help="1 = append the meter-band zoom as a 5th obs channel (run 12)")
    ap.add_argument("--left-crop-channel", type=int, default=0,
                    help="1 = append the left-half crop as a 6th obs channel (run 24)")
    ap.add_argument("--aux-init", default="zero", choices=["zero", "copy"],
                    help="run 26: how to init conv1 weights for extra input "
                    "channels when --init has fewer channels: zero = inert "
                    "at load (old behaviour); copy = mean of old channels "
                    "(new channel live at load)")
    ap.add_argument("--mask-pin", type=int, default=0,
                    help="run 27: 1 = training-time action masking -- when "
                    "the env pin streak exceeds pin_grace, forbid move "
                    "actions D/DL/L/UL in the sampled distribution "
                    "(env.action_mask), forcing the policy to experience "
                    "unpinned states. Evals in train_ppo stay unmasked; "
                    "use eval_deterministic --mask-pin for masked eval.")
    ap.add_argument("--mask-symmetric", type=int, default=0,
                    help="run 35: 1 = mask also covers the RIGHT clamp "
                    "(forbid U/UR/R/DR while right-pinned). Use with "
                    "--mask-pin 1.")
    ap.add_argument("--kl-target", type=float, default=0.0,
                    help="run 15: if > 0, stop the PPO epoch loop for a batch once "
                    "approx KL ((ratio-1) - log ratio) exceeds this -- guards "
                    "against within-run drift (phase7/final KL 0.21, "
                    "phase8/final KL 0.59 vs phase7/best on fixed states)")
    ap.add_argument("--anchor-ref", default=None,
                    help="run 16: checkpoint to anchor against -- adds "
                    "anchor_beta * KL(current || ref), summed over the 4 heads, "
                    "to the PPO loss. Real trust region vs the reference policy: "
                    "the run-15 per-batch KL cap could not contain cumulative "
                    "drift (phase7 -> phase9 meanKL 0.203 over 30 batches).")
    ap.add_argument("--anchor-beta", type=float, default=0.0,
                    help="run 16: coefficient of the KL-to-reference penalty; "
                    "0 = disabled")
    ap.add_argument("--curriculum-frac", type=float, default=0.0,
                    help="run 38 (Phase 32): fraction of training episodes "
                    "that start from the curriculum state (near the death "
                    "zone) instead of boot. 0 = disabled (default, old "
                    "behaviour). 0.5 = half curriculum / half boot.")
    ap.add_argument("--curriculum-state", default="evidence/curriculum/state_1397.bin",
                    help="run 38: core save-state bytes for the curriculum start")
    ap.add_argument("--curriculum-rollout", default="evidence/curriculum/reference_rollout.npz",
                    help="run 38: npz with the reference rollout actions, "
                    "whose slice [start:start+warmup] is the warmup")
    ap.add_argument("--curriculum-start", type=int, default=1397,
                    help="run 38: step of the reference rollout the state "
                    "was captured after")
    ap.add_argument("--curriculum-warmup", type=int, default=3,
                    help="run 38: number of warmup actions replayed to "
                    "rebuild exact frame history + reward trackers")
    ap.add_argument("--greedy-rollout", type=int, default=0,
                    help="run 44 (Phase 38): 1 = collect training rollouts "
                    "with the argmax action (greedy) instead of sampling, "
                    "so the collected trajectories are the ones the "
                    "deterministic eval actually judges. The PPO update "
                    "itself is unchanged (logp from the argmax action's "
                    "distribution). See validate_greedy.py: in this "
                    "deterministic env, greedy collection from a fixed "
                    "boot state repeats one identical episode, so a "
                    "naive greedy batch has zero diversity.")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.save, exist_ok=True)
    os.makedirs("evidence", exist_ok=True)

    env = GradiusEnv(max_steps=args.max_steps, shaping=bool(args.shaping),
                     capsule_reward=args.capsule_reward,
                     death_penalty=args.death_penalty,
                     activation_reward=args.activation_reward,
                     hold_reward=args.hold_reward,
                     wasted_y_penalty=args.wasted_y_penalty,
                     meter_channel=bool(args.meter_channel),
                     left_crop_channel=bool(args.left_crop_channel),
                     pin_penalty=args.pin_penalty,
                     pin_grace=args.pin_grace,
                     pin_x_max=args.pin_x_max)
    print(f"shaping={bool(args.shaping)} capsule_reward={args.capsule_reward} "
          f"death_penalty={args.death_penalty} "
          f"activation_reward={args.activation_reward} "
          f"hold_reward={args.hold_reward} "
          f"wasted_y_penalty={args.wasted_y_penalty} "
          f"pin_penalty={args.pin_penalty} pin_grace={args.pin_grace} "
          f"pin_x_max={args.pin_x_max}")
    policy = GradiusPolicy(in_channels=4 + int(bool(args.meter_channel))
                                     + int(bool(args.left_crop_channel)))
    if args.init:
        load_init_compat(policy, args.init, aux_init=args.aux_init)
        print(f"initialized weights from {args.init}")
    # Run 16: frozen reference policy for the KL anchor (same arch; if the
    # ref checkpoint has fewer channels, zero-pad like load_init_compat).
    ref_policy = None
    if args.anchor_ref:
        ref_sd = torch.load(args.anchor_ref, map_location="cpu")
        ref_nch = int(ref_sd["cnn.0.weight"].shape[1])
        ref_policy = GradiusPolicy(in_channels=ref_nch)
        load_init_compat(ref_policy, args.anchor_ref)
        for p in ref_policy.parameters():
            p.requires_grad_(False)
        ref_policy.eval()
        print(f"KL anchor: ref={args.anchor_ref} beta={args.anchor_beta} "
              f"in_channels={ref_nch}")
    last_anchor_kl = 0.0
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    gamma, lam, clip, ent_coef, vf_coef = 0.99, 0.95, 0.2, 0.01, 0.5
    batch, minibatch, epochs = 1024, 256, 4

    curric = load_curriculum(args)
    obs, is_curric, cur_start = curriculum_reset(env, curric,
                                                 args.curriculum_frac)
    ep_scores = []
    ep_curric = []
    ep_curric_delta = []
    ep_caps_list, ep_deaths_list, ep_acts_list = [], [], []
    ep_hold_list, ep_wasted_list = [], []
    ep_pin_list = []
    cur_score = 0
    cur_caps, cur_deaths, cur_acts = 0, 0, 0
    cur_hold, cur_wasted = 0, 0
    cur_pin = 0
    best_mean = -1e9
    total = 0
    mask_hits = 0
    t0 = time.time()
    while total < args.steps:
        buf_p, buf_a, buf_lp, buf_v, buf_r, buf_d = [], [], [], [], [], []
        for _ in range(batch):
            p = torch.tensor(obs[None], dtype=torch.uint8)
            forbidden = env.action_mask(symmetric=bool(args.mask_symmetric)) if args.mask_pin else ()
            if forbidden:
                mask_hits += 1
            act, logp, v, _ = act_masked(policy, p, forbidden,
                                       deterministic=bool(args.greedy_rollout))
            obs2, r, term, trunc, info = env.step(act)
            done = term or trunc
            buf_p.append(obs)
            buf_a.append(act)
            buf_lp.append(logp)
            buf_v.append(v)
            buf_r.append(r)
            buf_d.append(float(done))
            cur_score = info["score"]
            cur_caps += info["capsule_event"]
            cur_deaths += info["death_event"]
            cur_acts += info["activation_event"]
            cur_hold = info["ep_hold_steps"]
            cur_wasted = info["ep_wasted_y"]
            cur_pin = info["ep_pin_steps"]
            obs = obs2
            total += 1
            if done:
                ep_scores.append(cur_score - cur_start)
                ep_curric.append(is_curric)
                if is_curric:
                    ep_curric_delta.append(cur_score - cur_start)
                ep_caps_list.append(cur_caps)
                ep_deaths_list.append(cur_deaths)
                ep_acts_list.append(cur_acts)
                ep_hold_list.append(cur_hold)
                ep_wasted_list.append(cur_wasted)
                ep_pin_list.append(cur_pin)
                cur_score = 0
                cur_caps, cur_deaths, cur_acts = 0, 0, 0
                cur_hold, cur_wasted = 0, 0
                cur_pin = 0
                obs, is_curric, cur_start = curriculum_reset(
                    env, curric, args.curriculum_frac)
                if total >= args.steps:
                    break
        with torch.no_grad():
            p = torch.tensor(obs[None], dtype=torch.uint8)
            _, _, last_v, _ = policy.act(p)
            last_v = last_v
        advs, rets = [], []
        gae, nxt = 0.0, last_v
        for i in reversed(range(len(buf_r))):
            delta = buf_r[i] + gamma * nxt * (1 - buf_d[i]) - buf_v[i]
            gae = delta + gamma * lam * (1 - buf_d[i]) * gae
            advs.append(gae)
            rets.append(gae + buf_v[i])
            nxt = buf_v[i]
        advs = np.array(advs[::-1])
        rets = np.array(rets[::-1])
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)
        P = torch.tensor(np.array(buf_p), dtype=torch.uint8)
        A = torch.tensor(np.array(buf_a), dtype=torch.long)
        LP = torch.tensor(buf_lp, dtype=torch.float32)
        V = torch.tensor(buf_v, dtype=torch.float32)
        ADV = torch.tensor(advs, dtype=torch.float32)
        RET = torch.tensor(rets, dtype=torch.float32)
        idx = np.arange(len(buf_r))
        kl_stop = False
        for _ in range(epochs):
            if kl_stop:
                break
            np.random.shuffle(idx)
            for s in range(0, len(idx), minibatch):
                b = idx[s:s + minibatch]
                lm, ls, lmi, lp, v = policy(P[b])
                dists = [torch.distributions.Categorical(logits=l) for l in (lm, ls, lmi, lp)]
                logp = sum(d.log_prob(A[b, k]) for k, d in enumerate(dists))
                log_ratio = logp - LP[b]
                ratio = torch.exp(log_ratio)
                if args.kl_target > 0:
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    if approx_kl.item() > args.kl_target:
                        print(f"KL stop: approx_kl={approx_kl.item():.4f} > "
                              f"target={args.kl_target} at step {total} "
                              f"(epoch {_}, minibatch {s // minibatch})")
                        kl_stop = True
                        break
                s1 = ratio * ADV[b]
                s2 = torch.clamp(ratio, 1 - clip, 1 + clip) * ADV[b]
                pg = -torch.min(s1, s2).mean()
                vf = F.mse_loss(v, RET[b])
                ent = sum(d.entropy() for d in dists).mean() / 4.0
                loss = pg + vf_coef * vf - ent_coef * ent
                if ref_policy is not None and args.anchor_beta > 0:
                    with torch.no_grad():
                        ref_logits = ref_policy(P[b])[:4]
                    anchor_kl = 0.0
                    for cur_l, ref_l in zip((lm, ls, lmi, lp), ref_logits):
                        p_cur = torch.softmax(cur_l, dim=-1)
                        logp_cur = torch.log_softmax(cur_l, dim=-1)
                        logp_ref = torch.log_softmax(ref_l, dim=-1)
                        anchor_kl = anchor_kl + (p_cur * (logp_cur - logp_ref)).sum(-1)
                    anchor_kl = anchor_kl.mean()
                    last_anchor_kl = float(anchor_kl.item())
                    loss = loss + args.anchor_beta * anchor_kl
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                opt.step()
        if ep_scores:
            mean_s = float(np.mean(ep_scores[-20:]))
            if mean_s > best_mean:
                best_mean = mean_s
                torch.save(policy.state_dict(), os.path.join(args.save, "best.pt"))
            if total % 5120 < batch:
                print(f"Step {total}: eps={len(ep_scores)}, mean_score(last20)={mean_s:.0f}, "
                      f"best={best_mean:.0f}, mean_caps={np.mean(ep_caps_list[-20:]):.2f}, "
                      f"mean_deaths={np.mean(ep_deaths_list[-20:]):.2f}, "
                      f"mean_acts={np.mean(ep_acts_list[-20:]):.2f}, "
                      f"mean_hold={np.mean(ep_hold_list[-20:]):.0f}, "
                      f"mean_wasted_y={np.mean(ep_wasted_list[-20:]):.0f}, "
                      f"mean_pin={np.mean(ep_pin_list[-20:]):.0f}, "
                      f"curric_eps={sum(ep_curric)}, "
                      f"mean_curric_delta={np.mean(ep_curric_delta) if ep_curric_delta else 0:.0f}, "
                      f"anchor_kl={last_anchor_kl:.4f}, "
                      f"mask_hits={mask_hits}/{total} "
                      f"({100.0 * mask_hits / max(total, 1):.1f}%), "
                      f"{total / (time.time() - t0):.1f} steps/s")
    torch.save(policy.state_dict(), os.path.join(args.save, "final.pt"))
    env.close()
    print(f"Training done in {time.time() - t0:.0f}s. Best mean score: {best_mean:.0f}")

    # Deterministic eval of best checkpoint + record one episode
    print("=== deterministic eval (best) ===")
    policy.load_state_dict(torch.load(os.path.join(args.save, "best.pt"), map_location="cpu"))
    policy.eval()
    scores, steps_list = evaluate(policy, args.eval_episodes, args.max_steps,
                                  record_path=args.eval_video,
                                  meter_channel=bool(args.meter_channel),
                                  left_crop_channel=bool(args.left_crop_channel))
    print(f"Eval: n={len(scores)} mean_score={np.mean(scores):.0f} min={min(scores)} "
          f"max={max(scores)} mean_steps={np.mean(steps_list):.0f}")


if __name__ == "__main__":
    main()
