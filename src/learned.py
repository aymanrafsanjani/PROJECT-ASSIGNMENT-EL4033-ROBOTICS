"""Learned policies: Deep Sets and a flat MLP baseline.

Both map (goal - p, v, attitude) and the obstacle set to attitude commands.
Training uses PyTorch; `NumpyPolicy` runs the same network with NumPy only.
"""
import numpy as np
import torch
import torch.nn as nn
from quad import QuadParams

M_TRAIN = 8       # largest obstacle count seen in training
S_DIM, O_DIM = 6, 4
P = QuadParams()


def features(x, goal, obstacles):
    """x (...,6), goal (...,2), obstacles (...,M,3) -> state and set features."""
    rel = goal - x[..., :2]
    s = np.concatenate([rel / 5.0, x[..., 2:4] / P.v_max, x[..., 4:6] / P.u_max], -1)
    d = obstacles[..., :2] - x[..., None, :2]
    dist = np.linalg.norm(d, axis=-1, keepdims=True)
    surf = dist - obstacles[..., 2:3] - P.radius
    o = np.concatenate([d / 5.0, obstacles[..., 2:3] + P.radius, np.minimum(surf, 5.0) / 2.0], -1)
    return s, o


class DeepSets(nn.Module):
    """u = u_max * tanh(rho([s, pool_j phi([o_j, s])])), pool in {max, sum}."""

    def __init__(self, pool="max", h=64, z=64):
        super().__init__()
        self.pool = pool
        self.phi = nn.Sequential(nn.Linear(O_DIM + S_DIM, h), nn.ReLU(), nn.Linear(h, h),
                                 nn.ReLU(), nn.Linear(h, z))
        self.rho = nn.Sequential(nn.Linear(z + S_DIM, 128), nn.ReLU(), nn.Linear(128, 128),
                                 nn.ReLU(), nn.Linear(128, 2))

    def forward(self, s, o, mask):
        e = self.phi(torch.cat([o, s[:, None].expand(-1, o.shape[1], -1)], -1))
        m = mask[..., None]
        if self.pool == "max":
            z = e.masked_fill(~m, -1e9).amax(1)
        else:
            z = (e * m).sum(1)
        return torch.tanh(self.rho(torch.cat([s, z], -1)))


class FlatMLP(nn.Module):
    """Same inputs, but the 8 nearest obstacles are sorted and concatenated."""

    def __init__(self, h=168):      # 35.3 k weights, Deep Sets has 34.9 k
        super().__init__()
        self.pool = "flat"
        self.rho = nn.Sequential(nn.Linear(S_DIM + M_TRAIN * O_DIM, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2))

    def forward(self, s, o, mask):
        key = torch.where(mask, o[..., 3], torch.full_like(o[..., 3], 1e6))
        idx = key.argsort(1)[:, :M_TRAIN]
        o = torch.gather(o * mask[..., None], 1, idx[..., None].expand(-1, -1, O_DIM))
        return torch.tanh(self.rho(torch.cat([s, o.flatten(1)], -1)))


def make_net(kind):
    return FlatMLP() if kind == "mlp" else DeepSets(pool=kind.split("_")[1])


class NumpyPolicy:
    """Closed-loop wrapper with NumPy inference (one sample)."""

    def __init__(self, net):
        def layers(seq):
            return [(m.weight.detach().numpy().astype(float), m.bias.detach().numpy().astype(float))
                    for m in seq if isinstance(m, nn.Linear)]
        self.pool = net.pool
        self.rho = layers(net.rho)
        self.phi = layers(net.phi) if hasattr(net, "phi") else None

    @staticmethod
    def _run(layers, a):
        for i, (W, b) in enumerate(layers):
            a = a @ W.T + b
            if i < len(layers) - 1:
                a = np.maximum(a, 0)
        return a

    def reset(self):
        pass

    def __call__(self, x, goal, obstacles):
        s, o = features(x, goal, obstacles)
        if self.phi is None:
            o = o[np.argsort(o[:, 3])[:M_TRAIN]]
            z = np.zeros(M_TRAIN * O_DIM); z[:o.size] = o.ravel()
        else:
            e = self._run(self.phi, np.concatenate([o, np.broadcast_to(s, (len(o), S_DIM))], 1))
            if len(e) == 0:
                z = np.full(self.phi[-1][1].shape, 0.0 if self.pool == "sum" else -1e9)
            else:
                z = e.max(0) if self.pool == "max" else e.sum(0)
        return P.u_max * np.tanh(self._run(self.rho, np.concatenate([s, z])))


# ---------------------------------------------------------------- training
class Dataset:
    """Growing list of (state, goal, padded obstacles, mask, expert action)."""

    def __init__(self):
        self.parts = []

    def add(self, x, goal, obstacles, u):
        n, m = len(x), len(obstacles)
        O = np.zeros((n, M_TRAIN, 3)); O[:, :m] = obstacles
        K = np.zeros((n, M_TRAIN), bool); K[:, :m] = True
        self.parts.append((x, np.tile(goal, (n, 1)), O, K, u))

    def arrays(self):
        return [np.concatenate(a) for a in zip(*self.parts)]

    def __len__(self):
        return sum(len(p[0]) for p in self.parts)

    def tensors(self):
        x, g, O, K, u = self.arrays()
        s, o = features(x, g, O)
        return [torch.tensor(a, dtype=torch.float32) for a in (s, o)] + [
            torch.tensor(K), torch.tensor(u / P.u_max, dtype=torch.float32)]


# y-mirror: the dynamics are symmetric under (py, vy, phi, phi_cmd) -> -(.)
S_FLIP = torch.tensor([1., -1., 1., -1., -1., 1.])
O_FLIP = torch.tensor([1., -1., 1., 1.])
U_FLIP = torch.tensor([-1., 1.])


def fit(net, data, steps, lr=1e-3, batch=512, seed=0):
    s, o, k, u = data
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.02)
    hist = []
    for _ in range(steps):
        i = torch.randint(len(s), (batch,), generator=gen)
        si, oi, ui = s[i], o[i], u[i]
        f = torch.rand(batch, 1, generator=gen) < 0.5
        si = torch.where(f, si * S_FLIP, si)
        oi = torch.where(f[..., None], oi * O_FLIP, oi)
        ui = torch.where(f, ui * U_FLIP, ui)
        loss = nn.functional.smooth_l1_loss(net(si, oi, k[i]), ui, beta=0.1)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sch.step()
        hist.append(loss.item())
    return hist


@torch.no_grad()
def rmse_deg(net, data):
    s, o, k, u = data
    e = [((net(s[i:i + 8192], o[i:i + 8192], k[i:i + 8192]) - u[i:i + 8192]) ** 2).sum()
         for i in range(0, len(s), 8192)]
    return float(np.rad2deg(P.u_max) * np.sqrt(sum(e) / u.numel()))


class SafetyFilter:
    """Second-order CBF filter around a policy (the hybrid controller).

    The commanded attitude is read as a desired acceleration a. For every
    obstacle, h = |p-o|^2 - D^2 gives the half-plane 2 d'a >= -(2|v|^2 +
    (l1+l2) h' + l1 l2 h) and a is projected on their intersection by
    cyclic (Hildreth) projections. The attitude lag is ignored; `margin`
    is meant to absorb it.
    """

    def __init__(self, policy, margin=0.10, l1=3.0, l2=3.0, sweeps=30):
        self.pi, self.margin, self.l1, self.l2, self.sweeps = policy, margin, l1, l2, sweeps
        self.active = 0

    def reset(self):
        self.pi.reset(); self.active = 0

    def __call__(self, x, goal, obstacles):
        u = self.pi(x, goal, obstacles)
        g, v = 9.81, x[2:4]
        a = np.array([g * np.tan(u[1]), -g * np.tan(u[0]) / np.cos(u[1])]) - P.drag * v
        d = x[:2] - obstacles[:, :2]
        h = (d ** 2).sum(1) - (obstacles[:, 2] + P.radius + self.margin) ** 2
        A = 2 * d
        b = -(2 * v @ v + (self.l1 + self.l2) * (A @ v) + self.l1 * self.l2 * h)
        if np.all(A @ a >= b):
            return u
        self.active += 1
        lam, nn2 = np.zeros(len(b)), (A ** 2).sum(1)
        for _ in range(self.sweeps):
            for j in range(len(b)):
                new = max(0.0, lam[j] + (b[j] - A[j] @ a) / nn2[j])
                a = a + (new - lam[j]) * A[j]
                lam[j] = new
        a = a + P.drag * v
        th = np.arctan(a[0] / g)
        return np.clip(np.array([-np.arctan(a[1] * np.cos(th) / g), th]), -P.u_max, P.u_max)
