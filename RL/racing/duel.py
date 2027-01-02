"""Two cars on the track: learn to get past a slower one without touching it.

  uv run duel.py train RUN_DIR MINUTES FROM.pt [TRACK]   start from a driver that can already lap alone
  uv run duel.py test  POLICY.pt [TRACK ...]             start behind a slower LQR car: how often does it get past?

The other car is the LQR driver from compare.py on a more cautious plan. It doesn't react. The driver sees where the other
car is and how fast, and learns as in polish.py. A simple planner tells it which side to pass on. Two more rules: gaining on the other car earns points and touching costs them. In tests, a touch ends the race.
"""

import sys
from types import SimpleNamespace
from pathlib import Path
import torch

torch.set_flush_denormal(True)  # before any other work: threads already running would miss it, and crawl
import car
from compare import Lqr, plan
from drive import DT, OBS, Cars, Policy, Road
from track import CHECK, TEST, TRAIN, versions

LENGTH = 4.6  # m, nose to tail
RIVALS = (
    (0.75, 0.6),
    (0.75, 0.8),
    (0.82, 0.8),
    (0.82, 1),
)  # the slower cars: how much grip and engine power their plans count on
PLAN = [(g, 0.6, 0.075, p) for g, p in RIVALS]
SEE, EXTRA = 70.0, 8  # m: how far away it sees the other car; numbers that describe it
ALONE, TOUCH = 0.15, 0.1  # share of practice with nobody else about; how much touching costs in the end.
# From the start, it only learnt to sit behind: at first it may drive through the other car
LANE, CLEAR = (
    0.06,
    2.7,
)  # cost of being in the way of the other car when close; sideways distance that clears it (m)
PASS = 0.05  # points for each metre gained on the other car, within 60 m of it. Paying only for the
# last few metres taught it to hang back 50 m, out of trouble


class Rivals(Lqr):
    """One LQR driver for every pace: each car follows its own pace's plan."""

    def __init__(self, names, mirror):
        super().__init__([(n, p) for p in PLAN for n in names], None, mirror)
        self.m = len(names)

    def pick(self, k, pace):
        return torch.where(k < self.m, pace * self.m + k, (len(RIVALS) + pace) * self.m + k - self.m)


class Duel(Cars):
    """Each of n cars with one LQR car near it. The other car has less grip, and often less power, so it is slower."""

    def __init__(self, road, names, n, mirror=False, grip=car.GRIP, **kw):
        super().__init__(road, n, grip=grip, **kw)
        self.other = Cars(road, n, self.sub)
        self.lqr = Rivals(names, mirror)
        assert len(road.count) * len(RIVALS) == len(self.lqr.count)
        self.alone, self.test, self.scale = torch.zeros(n, dtype=torch.bool), False, grip / car.GRIP
        self.bonus = torch.zeros(n)
        self.go = torch.ones(n)
        self.pace_of(torch.arange(n) % len(RIVALS))

    def pace_of(self, pace):
        self.pace = pace
        w = torch.tensor(RIVALS)[pace]
        self.other.grip, self.other.power = (
            car.GRIP * self.scale * w[:, 0] / 0.97,
            car.POWER * w[:, 1],
        )  # its plan leaves the usual 3%

    def plan(self, who, s):
        return self.lqr.at(
            self.lqr.pick(self.k[who], self.pace[who]),
            s % (self.road.count[self.k[who]] * self.road.ds[self.k[who]]),
            self.lqr.x,
        )[0]

    def put(self, who, gap):
        """Put the other car this far up the road (m) from these ones, on its plan."""
        o = self.other
        o.x, o.s = o.x.clone(), o.s.clone()
        s = self.s[who].detach() + gap
        o.k[who], o.s[who] = self.k[who], s
        o.x[who] = self.plan(who, s)

    def reset(self, who):
        """A few cars alone, a quarter nearly alongside the other car, the rest closing on it from behind."""
        super().reset(who)
        m = len(who)
        u = lambda: torch.rand(m, generator=self.g)
        self.alone = self.alone.clone()
        self.alone[who] = u() < ALONE
        beside = u() < 0.3
        self.put(who, torch.where(beside, 10 * u() - 2, 8 + 37 * u()))
        o = self.other.x[who]
        mine = self.x[who].detach()
        l, r, v = self.road.at(
            self.k[who], self.s[who].detach(), self.road.left, self.road.right, self.road.pace
        )
        half = car.WIDTH / 2
        left = l - half - o[:, 3] > o[:, 3] + r - half
        room = torch.where(left, l - half - o[:, 3], o[:, 3] + r - half)
        beside &= room > 2.6  # on the side with more room
        close = o.clone()
        close[:, 3] = o[:, 3] + torch.where(left, 1.0, -1.0) * (2.5 + (room - 2.5) * u() * 0.8)
        close[:, 0] = torch.minimum(o[:, 0] * (1 + 0.1 * u()), v.clamp(min=8))
        mine[:, 0] = torch.minimum(o[:, 0] * (1 + 0.15 * u()), v.clamp(min=8))
        self.x = self.x.clone()
        self.x[who] = torch.where(beside[:, None], close, mine)
        stuck = beside.logical_not() & (self.other.s[who] - self.s[who].detach() < 8)
        if stuck.any():
            self.put(who[stuck], torch.full((int(stuck.sum()),), 15.0))
        self.choose(who)
        self.go[who] = torch.where(
            beside, torch.where(left, 1.0, -1.0), torch.where(u() < 0.2, -self.go[who], self.go[who])
        )  # sometimes the worse side, to practise both
        self.look()

    def choose(self, who):
        """The planner: which side to pass on, +1 left or -1 right. The one with more room along the next 120 m of the other car's plan."""
        if not len(who):
            return
        o = self.other
        room = 0
        for d in (0, 30, 60, 90, 120):
            s = o.s[who] + d
            l, r = self.road.at(self.k[who], s, self.road.left, self.road.right)
            room = room + l - r - 2 * self.plan(who, s)[:, 3]
        self.go = self.go.clone()
        self.go[who] = torch.where(room > 0, 1.0, -1.0)

    def look(self):
        """Where the other car is along (m ahead) and across the road, and the room between the two bodies."""
        o = self.other
        self.ahead, self.side = o.s - self.s, o.x[:, 3] - self.x[:, 3]
        (kap,) = self.road.at(self.k, (self.s.detach() + o.s) / 2, self.road.kappa)
        along = self.ahead * (1 - kap * (self.x[:, 3] + o.x[:, 3]) / 2).clamp(
            min=0.1
        )  # metres on the ground rather than on the centre line
        part = torch.tensor([-1.0, 0.0, 1.0]) * (LENGTH - car.WIDTH) / 2
        dot = lambda x: (part * x[:, 4:5].cos(), part * x[:, 4:5].sin())  # each car as three discs
        (ax, ay), (bx, by) = dot(self.x), dot(o.x)
        dx = along[:, None, None] + bx[:, None, :] - ax[:, :, None]
        dy = self.side[:, None, None] + by[:, None, :] - ay[:, :, None]
        self.sep = torch.where(
            self.alone, 99.0, (dx * dx + dy * dy + 1e-6).sqrt().amin((1, 2)) - car.WIDTH
        )  # negative when touching

    def move(self, rate, pedal):
        o = self.other
        before = self.ahead.clamp(-60, 60)
        with torch.no_grad():
            _, lost = o.move(
                *self.lqr.control(SimpleNamespace(k=self.lqr.pick(o.k, self.pace), s=o.s, x=o.x))
            )
        gain, off = super().move(rate, pedal)
        self.look()
        self.touch = self.sep < 0
        self.lost = lost
        self.bonus = torch.where(
            self.alone, 0.0, PASS * (before - self.ahead.clamp(-60, 60))
        )  # paid for gaining on it, charged for dropping back
        l, r = self.road.at(self.k, self.s.detach(), self.road.left, self.road.right)
        half = car.WIDTH / 2
        room = torch.where(self.go > 0, l - half - o.x[:, 3], o.x[:, 3] + r - half)
        need = (room - 0.3).clamp(0, CLEAR)  # no further over than there is road
        short = (need + self.go * self.side).clamp(0, 1.5 * CLEAR) / CLEAR
        when = ((25 - self.ahead.abs()) / 15).clamp(
            0, 1
        )  # how far it still has to move over to get by on the chosen side
        self.bonus = self.bonus - torch.where(self.alone, 0.0, LANE * when * short**2)
        with torch.no_grad():
            self.choose(
                ((self.ahead > 35) & (self.ahead < 37)).nonzero()[:, 0]
            )  # decide before getting close, then stick to it
        end = off | (
            self.touch & self.test
        )  # in practice a touch costs points but the run goes on: ending it taught the car to hang back
        gone = ((lost & ~self.touch) | (self.ahead.abs() > SEE + 15)).nonzero()[
            :, 0
        ]  # out of sight: it comes back further up, still out of sight
        if len(gone) and not self.test:
            sep = self.sep
            self.put(gone, SEE + 10 * torch.rand(len(gone), generator=self.g))
            self.look()
            self.sep = sep
        return gain, end

    def see(self):
        o, x = self.other.x, self.x
        near = ((SEE - self.ahead.abs()) / 20).clamp(
            0, 1
        ) * ~self.alone  # fades in, so it never appears suddenly
        other = torch.stack(
            [
                self.ahead / 20,
                torch.tanh(self.ahead / 8),
                self.side / 3,
                (o[:, 0] - x[:, 0]) / 10,
                o[:, 3] / 4,
                (o[:, 4] - x[:, 4]) * 4,
                self.go,
                torch.ones_like(near),
            ],
            1,
        )
        return torch.cat([super().see(), other * near[:, None]], 1)


class Racer(Policy):
    """A driver that laps fast alone, kept as it is, plus a second network that adjusts its steering and pedal when another car is near.
    Training one network for both made it forget how to drive fast."""

    def __init__(self, layers=2):
        super().__init__(layers, OBS + EXTRA)
        self.solo = Policy(layers).requires_grad_(False)

    def steer(self, o):
        if o.shape[-1] == OBS:
            return self.solo.steer(o)
        return self.solo.steer(o[..., :OBS]) + o[..., -1:] * self.pi(
            self.norm(o)
        )  # the last input says how near: 0 is out of sight


def racer(path):
    """A saved racer, or a new one made from a driver that has only driven alone: its adjustments start at nothing."""
    w = torch.load(path, weights_only=True)["policy"]
    layers = sum(k.startswith("pi.") and "weight" in k for k in w) - 1
    new = Racer(layers)
    if "solo.mean" in w:
        new.load_state_dict(w)
        return new
    mine = new.state_dict()
    for k, v in w.items():
        mine["solo." + k] = v
        if mine[k].shape == v.shape:
            mine[k] = v.clone()
        else:
            mine[k] = torch.full_like(mine[k], 1.0 if k == "var" else 0.0)
            mine[k][..., :OBS] = v
    last = f"pi.{2 * layers}."
    mine[last + "weight"] *= 0
    mine[last + "bias"] *= 0
    new.load_state_dict(mine)
    return new


@torch.no_grad()
def races(pol, names, each=24, seconds=60, grip=car.GRIP):
    """Start up to 40 m behind each slower car, at places all round each track. Returns, for every race: the time to get past (s), and
    whether it touched or went off before then or in the 2 s after."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    n = len(names) * len(RIVALS) * each
    i = torch.arange(n)
    c = Duel(Road(names), names, n, sub=8, grip=grip)
    c.test = True
    c.pace_of(i % len(RIVALS))
    c.k = i // (len(RIVALS) * each)
    L = c.road.count[c.k] * c.road.ds[c.k]
    c.s = L * ((i // len(RIVALS)) % each) / each
    c.put(i, torch.zeros(n))
    c.x = c.other.x.clone()
    c.put(i, (c.x[:, 0] * 1.5).clamp(max=40))
    c.choose(i)
    c.look()
    drive = (
        (lambda c: pol.steer(c.see())) if isinstance(pol, Policy) else pol(c)
    )  # a network, or something that makes a driver (think.py)
    past, touch, off, void = torch.full((n,), float("nan")), *torch.zeros(3, n, dtype=torch.bool)
    for t in range(int(seconds / DT)):
        now = ~(touch | off | void | (past <= t * DT - 2))
        _, bad = c.act(drive(c))
        if not now.any():
            break
        touch |= c.touch & now
        off |= bad & ~c.touch & now
        void |= c.lost & now & past.isnan()  # void: the other car went off by itself
        past = torch.where(
            now & past.isnan() & (c.ahead < -LENGTH - 2), t * DT, past
        )  # clear by about half a car
    torch.set_num_threads(threads)
    return c.pace, past, touch, off, void


def report(pol, names, **kw):
    pace, past, touch, off, void = races(pol, names, **kw)
    clean = ~past.isnan() & ~touch & ~off
    for j, (g, p) in enumerate(RIVALS):
        m = (pace == j) & ~void
        pct = lambda x: f"{100 * x[m].float().mean():4.0f}%"
        t = past[m & clean]
        print(
            f"    other car with {100 * (1 - g / 0.97):2.0f}% less grip, {100 * (1 - p):2.0f}% less power: past cleanly {pct(clean)}, touched {pct(touch)}, went off {pct(off)}, stuck behind {pct(past.isnan() & ~touch & ~off)}, usually takes {t.median() if len(t) else float('nan'):.0f} s  ({int(m.sum())} races)",
            flush=True,
        )
    return float(clean[~void].float().mean()), float((touch | off)[~void].float().mean())


def solved(names):
    def ok(n):
        try:
            return all(plan(n, p) for p in PLAN)
        except ValueError:
            return False

    return [n for n in names if ok(n)]


def train(run, minutes, start, track=None):
    from polish import train as polish

    own = [track] if track else [t for t in TRAIN if t not in CHECK]
    names = own if track else solved(own + [s for t in own for s in versions(t, 4)])
    pol = racer(start)

    def exam(p):
        clean, bad = report(p, own if track else CHECK, each=24 if track else 8)
        return (
            1 - clean + 0.2 * bad
        )  # mostly clean passes: counting touches as much made sitting behind look best

    polish(
        run,
        minutes,
        pol,
        track,
        near=0.15,
        gamma=0.998,
        warm=50,
        every=5,
        touch=TOUCH,
        cars=lambda n: Duel(Road(names, mirror=not track), names, n, mirror=not track),
        exam=exam,
    )


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["train"]:
        train(Path(a[1]), float(a[2]), *a[3:5])
    elif a[:1] == ["test"]:
        pol = racer(a[1])
        for n in a[2:] or TEST:
            print(n)
            report(pol, [n])
    else:
        print(__doc__)
