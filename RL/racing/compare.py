"""A classical driver to compare with: follow a planned racing line with LQR.

  uv run compare.py POLICY.pt|FOLDER ... [TRACK ...]   lap times: learned drivers, the LQR driver, fastest possible

The plan is a lap from best.py that leaves something in hand: 3% of grip, 0.6 m at the edges, and tyres kept short
of sliding. Along it, LQR (the standard way to compute feedback for a known model) gives the steering and pedal
corrections for every 3 m of road. Unlike the policy, it needs the car's equations and a new plan for each track.
"""

import sys
from pathlib import Path
import numpy as np, torch
import car
from best import solve
from track import ALL, TEST, Track

PLANS = Path(__file__).parent / "plans"
# What a plan leaves in hand: share of grip used, room at the edges (m), most tyre slip (rad; grip peaks at about 0.1)
SPARE = 0.97, 0.6, 0.075  # the quickest that rarely goes off, on the practice tracks
FIELDS = ("vx", "vy", "r", "n", "mu", "delta")
Q = np.diag([1, 0.3, 15, 1 / 0.2, 1 / 0.03, 1 / 0.05]) ** 2 * 0.1  # how much each error matters...
R = np.diag([1 / 0.5, 1 / 0.3]) ** 2  # ...against how much correction it takes

LOOK = 0.025
BIG = np.array([3, 2, 0.4, 1, 0.1, 0.1])  # react no harder than this: LQR only holds for small errors


def plan(name, spare=SPARE):
    """A planned lap (state and control every 3 m) and the feedback gains along it. A fourth number in spare gives the car less engine power."""
    grip, room, slip, push = *spare, *[1] * (4 - len(spare))
    out = PLANS / "_".join(map(str, spare))
    file = out / f"{name}.npz"
    if not file.exists():
        solve(
            name,
            grip=car.GRIP * grip,
            margin=room,
            slip=slip,
            power=car.POWER * push,
            out=out,
            starts=1 if "_" in name else 4,
        )
    d = np.load(file)
    t = Track(name)
    N = len(d["s"])
    h = t.length / N
    if not d["solved"]:
        raise ValueError(f"no plan for {name}")
    x, u = np.stack([d[f] for f in FIELDS], 1), np.stack([d["rate"], d["pedal"]], 1)
    if "gains" in d:
        return h, x, u, d["gains"]

    def per_metre(z, kap):  # change per metre, as a function of state and control
        f, ds = car.derivatives(*z, kap, torch, car.GRIP * grip, car.POWER * push)
        return torch.stack(f) / ds

    J = torch.func.vmap(torch.func.jacrev(per_metre))(
        torch.tensor(np.hstack([x, u])), torch.tensor(t.at(d["s"], "kappa"))
    )
    M = torch.zeros(N, 8, 8, dtype=torch.float64)
    M[:, :6] = J * h
    M = torch.matrix_exp(M).numpy()
    A, B = M[:, :6, :6], M[:, :6, 6:]
    S = Q.copy()
    K = np.zeros((N, 2, 6))
    for _ in range(3):  # backwards round the lap until the gains repeat
        for i in reversed(range(N)):
            K[i] = np.linalg.solve(R + B[i].T @ S @ B[i], B[i].T @ S @ A[i])
            S = Q + A[i].T @ S @ (A[i] - B[i] @ K[i])
            S = (S + S.T) / 2
    np.savez(file, **d, gains=K)
    return h, x, u, K


class Lqr:
    """Follows one planned lap per track. Drives like the policy: 25 decisions a second."""

    def __init__(self, names, spare=SPARE, mirror=False):
        plans = [plan(*n) if isinstance(n, tuple) else plan(n, spare) for n in names]
        flip = np.array([1, -1, -1, -1, -1, -1])
        f2 = np.array([-1, 1])
        if mirror:
            plans += [(h, x * flip, u * f2, K * f2[:, None] * flip) for h, x, u, K in plans]
        cat = lambda i: torch.tensor(np.concatenate([p[i] for p in plans]), dtype=torch.float32)
        self.x, self.u, self.K = cat(1), cat(2), cat(3)
        self.h = torch.tensor([p[0] for p in plans], dtype=torch.float32)
        self.count = torch.tensor([len(p[1]) for p in plans])
        self.first = torch.cumsum(self.count, 0) - self.count
        self.start = self.x[self.first]  # on the plan
        self.big = torch.tensor(BIG, dtype=torch.float32)

    def at(self, k, s, *fields):
        i = s / self.h[k]
        j = i.floor()
        w = i - j
        j = j.long()
        n, o = self.count[k], self.first[k]
        return [
            torch.lerp(f[o + j % n], f[o + (j + 1) % n], w.view(-1, *[1] * (f.dim() - 1))) for f in fields
        ]

    def error(self, c):
        return c.x - self.at(c.k, c.s, self.x)[0]

    def control(self, c):
        """Steering rate and pedal. They hold for 40 ms, so aim at the middle of it."""
        u, K = self.at(c.k, c.s + c.x[:, 0] * LOOK, self.u, self.K)
        e = self.error(c).clamp(-self.big, self.big)
        a = u - (K @ e[..., None])[..., 0]
        return a[:, 0].clamp(-car.MAX_RATE, car.MAX_RATE), a[:, 1].clamp(-1, 1)

    def __call__(self, c):
        return c.move(*self.control(c))


def fastest(name, grip):
    """The fastest possible lap at this share of normal grip. On a slippery track even a perfect lap is slower."""
    from drive import optimum

    if grip == 1:
        return optimum(name)
    out = PLANS / f"best_{grip}"
    file = out / f"{name}.npz"
    if not file.exists():
        solve(name, grip=car.GRIP * grip, out=out)
    return float(np.load(file)["lap"])


def table(policies, names):
    """Lap times side by side, each compared with the fastest possible lap at that grip. A policy given as a folder has one file per track: the driver after practising there."""
    from drive import laps, load

    def driver(p):
        if not Path(p).is_dir():
            pol = load(p)
            return lambda grip: laps(lambda c: c.act(pol.steer(c.see())), names, grip=grip)
        each = [load(Path(p) / f"{n}.pt") for n in names]
        return lambda grip: [
            laps(lambda c: c.act(pol.steer(c.see())), [n], grip=grip)[0] for pol, n in zip(each, names)
        ]

    lqr = Lqr(names)
    who = [(Path(p).stem, driver(p)) for p in policies] + [("LQR", lambda grip: laps(lqr, names, grip=grip))]
    out = {}
    for label, grip in (("normal grip", 1.0), ("3% less grip", 0.97), ("6% less grip", 0.94)):
        times = out[label] = [d(car.GRIP * grip) for _, d in who]
        print(f"\n{label:14s}" + "".join(f"{w:>18s}" for w, _ in who) + f"{'fastest possible':>18s}")
        for i, n in enumerate(names):
            best = fastest(n, grip)
            print(
                f"{n:14s}"
                + "".join(
                    f"{f'{t[i]:.2f} s {100 * (t[i] / best - 1):+5.1f}%' if t[i] else 'off the track':>18s}"
                    for t in times
                )
                + f"{best:16.2f} s",
                flush=True,
            )
        done = [[x / fastest(n, grip) - 1 for n, x in zip(names, t) if x] for t in times]
        print(
            f"{'average':14s}"
            + "".join(
                f"{f'{len(d)}/{len(names)} ' + (f'{100 * np.mean(d):+5.1f}%' if d else '      '):>18s}"
                for d in done
            ),
            flush=True,
        )
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    known = [x for x in a if x in ALL]
    if a:
        table([x for x in a if x not in ALL], known or TEST)
    else:
        print(__doc__)
