"""On-policy actor/critic training. No replay targets or demonstration losses."""

import torch
import torch.nn as nn
import numpy as np
from actor import INPUT, HIDDEN, HEADS, weights_from

torch.set_num_threads(1)


def net(outputs, scale):
    layers = nn.Sequential(
        nn.Linear(INPUT, HIDDEN),
        nn.Tanh(),
        nn.Linear(HIDDEN, HIDDEN),
        nn.Tanh(),
        nn.Linear(HIDDEN, outputs),
    )
    for i in (0, 2, 4):
        nn.init.orthogonal_(layers[i].weight, scale if i == 4 else 1.414)
        nn.init.zeros_(layers[i].bias)
    return layers


def distributions(logits, actions):
    lp = ent = 0
    for j, x in enumerate(logits.split(HEADS, 1)):
        log_probs = x.log_softmax(1)
        lp = lp + log_probs.gather(1, actions[:, j : j + 1]).squeeze(1)
        ent = ent - (log_probs.exp() * log_probs).sum(1)
    return lp, ent


def gae(rew, values, end, gamma, lam):
    # time x trajectory. Padding is marked terminal and zeroed afterwards.
    a = torch.zeros_like(rew)
    nxt = 0
    for i in reversed(range(rew.shape[0])):
        mask = 1 - end[i]
        delta = rew[i] + gamma * mask * values[i + 1] - values[i]
        nxt = delta + gamma * lam * mask * nxt
        a[i] = nxt
    return a


class PPO:
    def __init__(self, lr=0.001, device="cpu", weights=None, entropy=0.01, clip=0.2):
        self.device = device
        self.pi = net(sum(HEADS), 0.06)
        self.v = net(1, 1)
        # Input prior on firing and conserving the meter. No direction prior.
        with torch.no_grad():
            self.pi[-1].bias[10] = 2.3
            self.pi[-1].bias[12] = 2.3
            self.pi[-1].bias[14] = -4.2
        if weights is not None:
            for p, w in zip(self.pi.parameters(), weights, strict=True):
                p.data.copy_(torch.from_numpy(w.T))
        self.pi.to(device)
        self.v.to(device)
        self.opt = torch.optim.Adam(self.pi.parameters(), lr=lr, eps=1e-5)
        self.vo = torch.optim.Adam(self.v.parameters(), lr=max(lr, 0.0015), eps=1e-5)
        self.entropy = entropy
        self.clip = clip

    def weights(self):
        return weights_from(self.pi)

    def save(self, path, counters):
        torch.save(
            dict(
                policy=self.pi.state_dict(),
                value=self.v.state_dict(),
                opt=self.opt.state_dict(),
                vo=self.vo.state_dict(),
                rng=torch.get_rng_state(),
                counters=counters,
            ),
            path,
        )

    def load(self, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        for name, k in [("pi", "policy"), ("v", "value"), ("opt", "opt"), ("vo", "vo")]:
            getattr(self, name).load_state_dict(data[k])
        torch.set_rng_state(data["rng"])
        return data["counters"]

    def update(
        self,
        episodes,
        epochs=5,
        bs=512,
        gamma=0.994,
        lam=0.95,
        kl_limit=0.035,
        order_seed=None,
    ):
        n = len(episodes)
        m = max(len(x[1]) for x in episodes)
        inputs = np.zeros((m + 1, n, INPUT), np.float32)
        acts = np.zeros((m, n, 4), np.int64)
        rew = np.zeros((m, n), np.float32)
        end = np.ones_like(rew)
        valid = np.zeros_like(rew, dtype=bool)
        for i, (obs, actions, rewards, done) in enumerate(episodes):
            length = len(actions)
            inputs[: length + 1, i] = obs
            acts[:length, i] = actions
            rew[:length, i] = rewards
            end[:length, i] = done
            valid[:length, i] = 1
        x, a, r, d, ok = map(torch.from_numpy, (inputs, acts, rew, end, valid))
        x = x.to(self.device)
        a = a[ok].to(self.device)
        with torch.no_grad():
            val = self.v(x).squeeze(-1).cpu()
            adv = gae(r, val, d, gamma, lam)[ok].to(self.device)
            ret = adv + val[:-1][ok].to(self.device)
            x = x[:-1][ok.to(self.device)]
            lp, _ = distributions(self.pi(x), a)
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
        count = 0
        kl = 0.0
        # Deterministic CPU shuffles for paired hardware benchmarks only.
        rng = (
            torch.Generator().manual_seed(order_seed)
            if order_seed is not None
            else None
        )
        for epoch in range(epochs):
            order = (
                torch.randperm(len(x), device=self.device)
                if rng is None
                else torch.randperm(len(x), generator=rng).to(self.device)
            )
            for j in order.split(bs):
                old = lp[j]
                logp, ent = distributions(self.pi(x[j]), a[j])
                logratio = logp - old
                ratio = logratio.exp()
                loss = (
                    -torch.minimum(
                        adv[j] * ratio,
                        adv[j] * ratio.clamp(1 - self.clip, 1 + self.clip),
                    ).mean()
                    - self.entropy * ent.mean()
                )
                vloss = 0.5 * (self.v(x[j]).flatten() - ret[j]).square().mean()
                self.vo.zero_grad(set_to_none=True)
                vloss.backward()
                nn.utils.clip_grad_norm_(self.v.parameters(), 1.0)
                self.vo.step()
                kl = float((ratio.detach() - 1 - logratio.detach()).mean())
                if kl > kl_limit:
                    break
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.pi.parameters(), 0.5)
                self.opt.step()
                count += 1
            if kl > kl_limit:
                break
        return dict(
            n=len(x),
            kl=round(kl, 5),
            ent=round(float(ent.detach().mean()), 3),
            gradient_steps=count,
            value_loss=round(float(vloss.detach()), 4),
            reward=round(float(rew.sum() / n), 4),
        )
