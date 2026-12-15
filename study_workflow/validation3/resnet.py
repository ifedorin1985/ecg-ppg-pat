"""Matched stride-one ResNet1D models. Run python -B validation3/resnet.py from the project root."""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "resweights"
SEEDS = (71, 117, 208)
KINDS = ("relative", "aug")


def grouped_conv(channels, width):
    return nn.Conv1d(channels, 8, width, groups=2, stride=1,
                     padding=width // 2, padding_mode="circular")


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = nn.Sequential(grouped_conv(8, 5), nn.GELU(), grouped_conv(8, 3))

    def forward(self, x):
        return F.gelu(x + self.branch(x))


class ResNet1D(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.rel = True
        self.kind = kind
        self.enc = nn.Sequential(grouped_conv(4, 9), nn.GELU(), Block(), Block())
        self.head = nn.Linear(16, 1, bias=False)
        self.lag = nn.Sequential(nn.Linear(4 * 41, 16), nn.Tanh(), nn.Linear(16, 1, bias=False))
        self.g = torch.Generator().manual_seed((1800 + torch.initial_seed()) % (2**64))
        assert sum(p.numel() for p in self.parameters()) == 3368

    def forward(self, x):
        n, _, _, t = x.shape
        if self.kind == "aug" and self.training:
            k = torch.randint(-20, 21, (n,), generator=self.g) + 71
            idx = (torch.arange(t)[None, :] - k[:, None]) % t
            x = x.clone()
            x[:, :, 0] = x[:, :, 0].gather(2, idx[:, None].expand(-1, 2, -1))
        e, p = x.flatten(0, 1).unbind(1)
        z = self.enc(torch.stack((e, e.abs(), p, 5 * (p - p.roll(1, -1))), 1))
        mu, sd = z.mean(-1), z.std(-1, unbiased=False)
        pool = torch.cat((mu, sd), 1).reshape(n, 2, -1)
        base = self.head((pool[:, 1] - pool[:, 0]) * 10).flatten()
        a, b = ((z - mu[..., None]) / (sd[..., None] + 1e-5)).chunk(2, 1)
        cc = torch.fft.irfft(torch.fft.rfft(a).conj() * torch.fft.rfft(b), n=t) / t
        if self.kind == "relative":
            cc = cc.reshape(n, 2, 4, t)
            f = torch.fft.rfft(F.normalize(cc - cc.mean(-1, keepdim=True), dim=-1, eps=1e-6))
            cc = torch.fft.irfft(f[:, 0].conj() * f[:, 1], n=t)
        local = torch.cat((cc[..., -20:], cc[..., :21]), -1)
        q = F.softmax(12 * local, dim=-1)
        if self.kind == "relative":
            v = ((q - q.flip(-1)) * 5).flatten(1)
        else:
            q = q.reshape(n, 2, -1)
            v = (q[:, 1] - q[:, 0]) * 5
        return base + (self.lag(v) - self.lag(-v)).flatten() / 2


def load_resnet(kind, seed):
    """Return one frozen CPU checkpoint. Input has shape [pairs, 2, 2, time]."""
    if seed not in SEEDS:
        raise ValueError(seed)
    with torch.random.fork_rng(devices=[]):
        net = ResNet1D(kind)
    checkpoint = WEIGHTS / f"{kind}_{seed}.pt"
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return net.eval().requires_grad_(False)


def train():
    # Execute the existing source-only loader and training loop unchanged.
    sys.path.insert(0, str(HERE.parent / "temporal_v2"))
    import core
    assert tuple(core.SEEDS) == SEEDS
    torch.set_num_threads(3)
    x, y, w = core.vital()
    assert x.shape == (959, 2, 2, 1000)
    print("VitalDB", tuple(x.shape), "threads", torch.get_num_threads(), flush=True)
    WEIGHTS.mkdir(exist_ok=True)
    old_weights, old_make = core.WEIGHTS, core.make
    try:
        core.WEIGHTS, core.make = WEIGHTS, ResNet1D
        for kind in KINDS:
            for seed in SEEDS:
                core.run(kind, seed, x, y, w)
    finally:
        core.WEIGHTS, core.make = old_weights, old_make


if __name__ == "__main__":
    train()
