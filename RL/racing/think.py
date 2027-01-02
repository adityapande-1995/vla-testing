"""Racing another car by thinking ahead: a few times a second, imagine each of a handful of moves for the next few seconds and take the best.

  uv run think.py POLICY.pt TRACK [RIVAL ...]    start behind another car, all round the track: how often does it get past?
                                                 RIVAL: slow0 to slow3 (slower LQR cars), lqr (at full speed), alone (the same driver, not thinking), self (thinking too),
                                                 weak (thinking too, with 20% less power), level (thinking too, starting side by side)

The driving itself is done by a driver that only ever learnt to lap alone. To send it past on one side, it is shown a narrower road,
with the other car's part of it missing. To make it wait, its pedal is held back. It doesn't know what the other car will do: it
guesses, from watching, which of two usual lines it follows and how fast. Two rules, as in real racing: a car in front
drives as if alone until the other is alongside, and the car behind allows for the one in front being slower than it thinks.
"""

import sys
from types import SimpleNamespace
import numpy as np, torch
from duel import LENGTH, PLAN, RIVALS  # first: it sets how torch handles tiny numbers
import car
from compare import Lqr
from drive import AHEAD, DT, EDGES, Cars, Road, laps, load

FULL, LIFT, HOLD = 0, 1, 2
MOVES = torch.tensor(
    [
        (0, FULL, 0),
        (1, FULL, 0),
        (-1, FULL, 0),
        (1, LIFT, 0),
        (-1, LIFT, 0),
        (1, HOLD, 7),
        (-1, HOLD, 7),
        (0, HOLD, 8),
        (0, HOLD, 14),
        (0, HOLD, 24),
    ]
)
# side to go (+1 left, 0 ignore it, -1 right), what to do with the pedal, gap to keep (m)
SECONDS, EVERY = 4.0, 3  # how far it imagines; decisions between thinking again
SPACE, TIGHT = 0.9, 0.8  # m: room the narrower road leaves next to the other car; closer than this is risky
TOW, TOW_LENGTH = (
    0.3,
    25.0,
)  # slipstream: the most drag it takes away, and how fast that fades with distance (m)
EARLY = 2.5  # m: how much sooner than guessed the car in front may slow down
I, J = 10 + len(AHEAD), len(EDGES)  # where the road's edges are among the driver's inputs


def meet(road, a, b):
    """Where car b is from car a: metres ahead, metres to the left, and the room between the two bodies (below 0 when touching)."""
    ahead, side = b.s - a.s, b.x[:, 3] - a.x[:, 3]
    (kap,) = road.at(a.k, (a.s + b.s) / 2, road.kappa)
    along = ahead * (1 - kap * (a.x[:, 3] + b.x[:, 3]) / 2).clamp(min=0.1)
    part = torch.tensor([-1.0, 0.0, 1.0]) * (LENGTH - car.WIDTH) / 2
    dot = lambda x: (part * x[:, 4:5].cos(), part * x[:, 4:5].sin())  # each car as three discs
    (ax, ay), (bx, by) = dot(a.x), dot(b.x)
    dx = along[:, None, None] + bx[:, None, :] - ax[:, :, None]
    dy = side[:, None, None] + by[:, None, :] - ay[:, :, None]
    return ahead, side, (dx * dx + dy * dy).sqrt().amin((1, 2)) - car.WIDTH


def drag(ahead, side):
    return car.DRAG * (
        1
        - TOW
        * torch.where(
            ahead > LENGTH / 2, (-(ahead - LENGTH).clamp(min=0) / TOW_LENGTH - (side / 1.5) ** 2).exp(), 0.0
        )
    )


class Lines(Lqr):
    """Two ways round the track that another car might follow: the planned lap (0), and the lap this driver would do itself (1)."""

    def __init__(self, name, pol):
        super().__init__([name])
        N = len(self.x)
        s = float(self.h[0]) * np.arange(N)
        _, (p,) = laps(lambda c: c.act(pol.steer(c.see())), [name], trace=True)
        own = np.stack(
            [
                np.interp(s, p[:, 1] % (s[-1] + float(self.h[0])), p[:, i], period=s[-1] + float(self.h[0]))
                for i in range(2, 8)
            ],
            1,
        )
        self.x = torch.cat([self.x, torch.tensor(own, dtype=torch.float32)])
        self.h, self.count, self.first = self.h.repeat(2), self.count.repeat(2), torch.tensor([0, N])


class Guess:
    """What the other car will do: drift back to one of the two lines, at its own share of that line's speed. It learns by watching which line
    fits best, and the share, once for slow places and once for fast ones, as a car can be short of grip or of power."""

    def __init__(self, lines, n):
        self.lines, self.paces, self.miss = lines, torch.ones(n, 2, 2), None
        self.k = torch.zeros(n, dtype=torch.long)
        self.pace = self.paces[:, 0]

    def usual(self, k, s):
        L = self.lines
        return L.at(k, s, L.x)[0]

    @staticmethod
    def mix(v):
        w = ((v - 35) / 20).clamp(0, 1)
        return torch.stack([1 - w, w], 1)

    def watch(self, it):
        miss = []
        first = self.miss is None
        for j in (0, 1):
            u = self.usual(torch.full_like(it.k, j), it.s)
            now = it.x[:, 0] / u[:, 0]
            w = self.mix(u[:, 0])
            if first:
                self.paces[:, j] = now[:, None]
            wrong = now - (self.paces[:, j] * w).sum(1)
            self.paces[:, j] = (self.paces[:, j] + 0.03 * w * wrong[:, None]).clamp(0.3, 1.2)
            miss.append((it.x[:, 3] - u[:, 3]).abs() + 10 * wrong.abs())
        miss = torch.stack(miss, 1)
        self.miss = miss if first else self.miss + 0.02 * (miss - self.miss)
        self.k = self.miss.argmin(1)
        self.pace = self.paces[torch.arange(len(self.k)), self.k]


class Thinker:
    def __init__(self, pol, road, lines, n):
        self.pol, self.road, self.guess = pol, road, Guess(lines, n)
        self.now = torch.zeros(n, dtype=torch.long)
        self.t = 0

    def steer(self, me, it, line, drift, move):
        """What the driver does when told to make these moves. line is the one the other car follows, and drift how far it is from that."""
        side, how, gap = MOVES[move].unbind(1)
        o = me.see()
        half = car.WIDTH / 2
        road = self.road
        n = len(move)
        v, w = me.x[:, 0], it.x[:, 0]
        ahead = it.s - me.s
        near = ahead.abs() < 70
        s = me.s[:, None] + EDGES
        apart = (
            ahead[:, None] + EDGES * (w / v)[:, None] - EDGES
        ).abs()  # how far apart the two will be when it gets there
        there = ((16 - apart) / 8).clamp(0, 1) * (near & (side != 0))[:, None]
        line = (
            self.guess.usual(line[:, None].expand(s.shape).reshape(-1), s.reshape(-1))[:, 3].view(s.shape)
            + drift[:, None] * (-(s - it.s[:, None]).clamp(min=0) / 120).exp()
        )
        l, r = road.at(me.k, s, road.left, road.right)
        keep = l + r - 2.7  # never leave less than a car's width and a bit
        cut = lambda edge, z: torch.minimum((edge - z).clamp(min=0), keep) * there
        r = r - torch.where(side[:, None] > 0, cut(r, -(line + half + SPACE)), 0.0)
        l = l - torch.where(side[:, None] < 0, cut(l, line - half - SPACE), 0.0)
        o[:, 6], o[:, 7] = (l[:, 0] - half - me.x[:, 3]) / 4 - 1, (r[:, 0] - half + me.x[:, 3]) / 4 - 1
        o[:, I : I + J], o[:, I + J :] = l / 4 - 1.5, r / 4 - 1.5
        a = self.pol.steer(o).clamp(-1, 1)
        p = a[:, 1]
        behind = near & (ahead > -LENGTH)
        p = torch.where(behind & (how == LIFT), p.clamp(max=-0.1), p)
        p = torch.where(
            behind & (how == HOLD), torch.minimum(p, ((w + (ahead - gap) / 1.5 - v) * 0.3).clamp(-1, 1)), p
        )
        return torch.stack([a[:, 0], p], 1)

    def imagine(self, me, it, who):
        """Try every move for these cars. Returns a score for each: metres gained, less a lot for a touch or leaving the road."""
        m = len(MOVES)
        rep = lambda x: x[who].repeat_interleave(m, 0) if torch.is_tensor(x) and x.dim() else x
        z = Cars(self.road, len(who) * m)
        g = self.guess
        for f in ("x", "s", "k", "pedal", "feel", "grip", "power"):
            setattr(z, f, rep(getattr(me, f)))
        o = SimpleNamespace(s=rep(it.s), x=rep(it.x).clone(), k=z.k)
        pace = rep(g.pace)
        line = rep(g.k)
        u = g.usual(line, o.s)
        first = o.s
        d0 = o.x[:, 3] - u[:, 3]
        odd = o.x[:, 0] / u[:, 0] - (pace * g.mix(u[:, 0])).sum(1)
        drift = d0  # its pace right now may not be its usual one
        move = torch.arange(m).repeat(len(who))
        T = int(SECONDS / DT)
        bad = torch.full((z.n,), float(T))
        tight = torch.zeros(z.n)
        s0 = z.s
        for t in range(T):
            a = self.steer(z, o, line, drift, move)
            ahead, side, _ = meet(self.road, z, o)
            z.drag = drag(ahead, side)
            _, off = z.act(a)
            (kap,) = self.road.at(o.k, o.s, self.road.kappa)
            o.s = o.s + DT * o.x[:, 0] / (1 - o.x[:, 3] * kap)
            u = g.usual(line, o.s)
            drift = d0 * (-(o.s - first) / 120).exp()
            o.x = u.clone()
            o.x[:, 0] = u[:, 0] * ((pace * g.mix(u[:, 0])).sum(1) + odd * (0.97**t))
            o.x[:, 3] = u[:, 3] + drift
            ahead, _, sep = meet(self.road, z, o)
            near = SimpleNamespace(
                s=torch.where(
                    ahead > LENGTH / 2, torch.maximum(o.s - EARLY * min(1, t * DT), z.s + LENGTH / 2), o.s
                ),
                x=o.x,
            )
            bad = torch.where((off | (sep < 0)) & (bad > t), float(t), bad)
            tight = torch.maximum(
                tight, (TIGHT - torch.minimum(sep, meet(self.road, z, near)[2])) * (1 - 0.5 * t / T)
            )
        ahead = o.s - z.s
        return (
            (z.s - s0).clamp(-50, 500)
            + 3 * (ahead < -LENGTH)
            - 60 * (tight / TIGHT).clamp(0, 1) ** 2 * TIGHT
            - torch.where(bad < T, 1000 - 5 * bad, 0.0)
        ).view(-1, m)

    def __call__(self, me, it):
        g = self.guess
        g.watch(it)
        if self.t % EVERY == 0:
            gap = it.s - me.s
            who = ((gap > -LENGTH) & (gap < 80)).nonzero()[:, 0]
            self.now = self.now * 0 if not len(who) else self.now
            if len(who):
                score = self.imagine(me, it, who)
                score[torch.arange(len(who)), self.now[who]] += 0.5
                new = torch.zeros_like(self.now)
                new[who] = score.argmax(1)
                self.now = new
        self.t += 1
        a = self.steer(me, it, g.k, it.x[:, 3] - g.usual(g.k, it.s)[:, 3], self.now)
        return lambda: me.act(a)


class Alone:
    """The same driver without the thinking: it doesn't notice other cars."""

    def __init__(self, pol):
        self.pol = pol

    def __call__(self, me, it):
        a = self.pol.steer(me.see())
        return lambda: me.act(a)


class Planned:
    """An LQR car. It doesn't notice other cars."""

    def __init__(self, lqr):
        self.lqr = lqr

    def __call__(self, me, it):
        a = self.lqr.control(me)
        return lambda: me.move(*a)


def driver(kind, pol, road, name, n):
    if kind in ("self", "weak", "level"):
        return Thinker(pol, road, Lines(name, pol), n)
    return (
        Alone(pol)
        if kind == "alone"
        else Planned(Lqr([name]) if kind == "lqr" else Lqr([(name, PLAN[int(kind[4:])])]))
    )


@torch.no_grad()
def race(pol, name, kind, starts, gap=40.0, seconds=60.0, tow=True, other=None, me="self"):
    """One race from each start (m), behind another car. Yields both cars, the thinkers and who touched or went off, after every decision."""
    road = Road([name])
    n = len(starts)
    a, b = Cars(road, n, 8), Cars(road, n, 8)
    A, B = driver(me, pol, road, name, n), driver(kind, other or pol, road, name, n)
    first = B.lqr if hasattr(B, "lqr") else Lqr([name])
    if kind.startswith("slow"):
        g, p = RIVALS[int(kind[4:])]
        b.grip = b.grip * g / 0.97
        b.power = car.POWER * p
    b.s = starts.clone()
    b.x = first.at(b.k, b.s, first.x)[0]
    a.s = b.s - (b.x[:, 0] * 1.5).clamp(max=gap)
    a.x = first.at(a.k, a.s, first.x)[0]
    if kind == "weak":
        b.power = car.POWER * 0.8
    if kind == "level":  # either side of the middle, at the same speed, a little below the usual
        l, r = road.at(b.k, b.s, road.left, road.right)
        mid, out = (l - r) / 2, (l + r) / 4
        odd = torch.where(torch.arange(n) % 2 == 0, 1.0, -1.0)
        a.s = b.s.clone()
        a.x = b.x.clone()
        for c, z in ((a, odd), (b, -odd)):
            c.x[:, 3] = mid + z * out
            c.x[:, 0] *= 0.9
            c.x[:, 4] = 0
    for t in range(int(seconds / DT)):
        ahead, side, _ = meet(road, a, b)
        if tow:
            a.drag, b.drag = drag(ahead, side), drag(-ahead, -side)
        go, went = A(a, b), B(b, a)
        (_, offa), (_, offb) = go(), went()
        ahead, _, sep = meet(road, a, b)
        yield SimpleNamespace(
            t=t * DT, a=a, b=b, A=A, B=B, ahead=ahead, sep=sep, touch=sep < 0, offa=offa, offb=offb
        )


def report(pol, name, kind, each=24, label=None, **kw):
    """How each race ended. The car behind has to get clear by half a car and stay clean for 2 s. The race stops at any touch or trip off the road."""
    R = Road([name])
    L = float(R.count[0] * R.ds[0])
    starts = L * torch.arange(each) / each
    if kind == "level":
        s = R.ds[0] * torch.arange(int(R.count[0]))
        k = torch.zeros_like(s, dtype=torch.long)
        ok = torch.stack([R.at(k, s + d, R.kappa)[0].abs() < 1 / 400 for d in range(-20, 101, 10)]).all(0)
        s = s[ok]
        starts = s[torch.arange(each) * len(s) // each]  # side by side on a straight
    past = torch.full((each,), float("nan"))
    touch, off, void = torch.zeros(3, each, dtype=torch.bool)
    for w in race(pol, name, kind, starts, **kw):
        now = ~(touch | off | void | (past <= w.t - 2) & (kind != "level"))
        touch |= w.touch & now
        off |= w.offa & ~w.touch & now
        void |= w.offb & ~w.touch & now & ~off
        if not now.any():
            break
        past = torch.where(now & past.isnan() & (w.ahead < -LENGTH - 2), w.t, past)
    if kind == "level":
        ok = ~(touch | off | void)
        print(
            f"{name:12s} {label or kind:6s} touched {int(touch.sum()):2d}, went off {int((off | void).sum()):2d}, clean {int(ok.sum()):2d} of {each}; in front by more than a car at the end: {int((ok & (w.ahead < -LENGTH)).sum())} against {int((ok & (w.ahead > LENGTH)).sum())}",
            flush=True,
        )
        return
    clean = ~past.isnan() & ~touch & ~off & ~void
    t = past[clean]
    print(
        f"{name:12s} {label or kind:6s} past cleanly {int(clean.sum()):2d}, touched {int(touch.sum()):2d}, went off {int(off.sum()):2d}, other went off {int(void.sum()):2d}, stuck behind {int((~clean & ~touch & ~off & ~void).sum()):2d}  of {each}, usually takes {t.median() if len(t) else float('nan'):.0f} s",
        flush=True,
    )


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    torch.set_num_threads(1)
    for kind in a[2:] or ["slow0", "slow1", "slow2", "slow3", "level", "weak", "lqr"]:
        report(load(a[0]), a[1], kind, seconds=120.0 if kind in ("lqr", "weak", "self") else 60.0)
