"""Teach a driver by example: it copies an LQR driver that follows a planned lap, on many bent versions of real tracks.

  uv run imitate.py RUN_DIR MINUTES   keeps the best policy as RUN_DIR/best.pt, ready for drive.py train to improve

The teacher sees the plan; the learner sees only what drive.py's policy sees, so it has to work out the line from the
road ahead. The learner does the driving while the teacher says what it would have done (DAgger), so it also learns to
recover from its own mistakes. A car that strays too far from the plan starts again, as the teacher is no use there.
"""

import sys, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np, torch
import car
from compare import Lqr, plan
from drive import DT, Cars, Policy, Road, laps, optimum
from track import CHECK, TRAIN, VERSIONS, versions

FAR = torch.tensor([4, 2.5, 0.5, 1.5, 0.15, 0.15])  # further than this from the plan: start again


def solvable(name):
    torch.set_num_threads(1)
    try:
        plan(name)
        return True
    except ValueError as e:
        print("skipping", e, flush=True)
        return False


def planned(names):
    """Those the solver finds a plan for. The first time, this takes about 10 seconds a track on each core."""
    with get_context("spawn").Pool() as p:
        return [n for n, ok in zip(names, p.map(solvable, names, chunksize=1)) if ok]


def place(c, teacher, who, u):
    """Put these cars anywhere on the plan, slightly off it."""
    m = len(who)
    if not m:
        return
    k = torch.multinomial(teacher.count.float(), m, replacement=True, generator=c.g)
    s = u(m) * teacher.count[k] * teacher.h[k]
    x, p = teacher.at(k, s, teacher.x, teacher.u)
    c.k[who], c.s[who], c.pedal[who], c.feel[who], c.age[who] = k, s, p[:, 1].clamp(-1, 1), 0, 0
    c.x[who] = x + torch.randn(m, 6, generator=c.g) * FAR * 0.08
    c.grip[who] = car.GRIP * (0.96 + 0.07 * u(m))


def answer(c, teacher):
    """The teacher's steering and pedal here, as the two numbers the policy would give."""
    rate, pedal = teacher.control(c)
    lock = (0.12 + 70 / c.x[:, 0] ** 2).clamp(max=car.MAX_STEER)
    return torch.stack([((c.x[:, 5] + DT * rate) / lock).clamp(-1, 1), pedal], 1)


def miss(a, want):
    """How wrong an answer is. A little past full throttle, brake or lock is as good as full."""
    b = torch.where(want >= 0.999, a.clamp(max=1), a)
    b = torch.where(want <= -0.999, b.clamp(min=-1), b)
    return torch.nn.functional.smooth_l1_loss(b, want, beta=0.02, reduction="none") @ torch.tensor(
        [4.0, 1.0]
    ) + (a.abs() - 1.2).clamp(min=0).sum(1)


def train(run, minutes, n=1024, T=48, size=5_000_000, batch=4096):
    torch.manual_seed(0)
    run.mkdir(parents=True, exist_ok=True)
    own = [t for t in TRAIN if t not in CHECK]
    names = planned(own + [s for t in own for s in versions(t, VERSIONS)])
    print(len(names), "tracks, and their mirror images", flush=True)
    teacher = Lqr(names, mirror=True)
    c = Cars(Road(names, mirror=True), n)
    pol = Policy(3)
    u = lambda m: torch.rand(m, generator=c.g)
    for t, to in ((own, "practice"), (CHECK, "new")):
        print("teacher,", to, "tracks:", report(Lqr(t), t)[0])
    place(c, teacher, torch.arange(n), u)
    opt = torch.optim.Adam(pol.pi.parameters(), lr=1e-3)
    O, A = torch.zeros(size, pol.mean.numel()), torch.zeros(size, 2)
    at = have = steps = it = lost = seen = 0
    best = 9e9
    t0 = time.time()
    next_test = minutes / 15
    while True:
        mins = (time.time() - t0) / 60
        over = mins >= minutes
        left = max(0, 1 - mins / minutes)
        lead = max(0, 1 - it / 20)  # how often the teacher still drives
        with torch.no_grad():
            for _ in range(T):
                o = c.see()
                want = answer(c, teacher)
                keep = c.age > 0
                m = int(keep.sum())  # a car just placed has felt no forces yet
                i = torch.arange(at, at + m) % size
                O[i], A[i] = o[keep], want[keep]
                at = (at + m) % size
                have = min(have + m, size)
                if it == 0 and m:
                    pol.learn_scale(o[keep])
                a = pol.steer(o) + 0.03 * torch.randn(n, 2) if it else want
                a = torch.where((u(n) < lead)[:, None], want, a)
                _, off = c.act(a)
                far = off | (teacher.error(c).abs() > FAR).any(1)
                lost += int(far.sum())
                place(c, teacher, (far | (c.age > 750)).nonzero()[:, 0], u)
            if it == 0:
                pol.count.fill_(5e6)
        steps += n * T
        it += 1
        opt.param_groups[0]["lr"] = 1.5e-3 * max(left**1.5, 0.01)
        for _ in range(40):
            i = torch.randint(have, (batch,))
            loss = miss(pol.steer(O[i]), A[i]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if mins >= next_test or over:
            next_test = mins + minutes / 15
            (a, x), (b, y) = [report(lambda c: c.act(pol.steer(c.see())), t) for t in (own, CHECK)]
            print(
                f"{mins:5.1f} min  {steps / 1e6:5.1f}M  loss {loss.item():.4f}  strays every {n * T * DT * (it - seen) / max(lost, 1):5.0f} s   practice {a}   new {b}",
                flush=True,
            )
            lost, seen = 0, it
            torch.save({"policy": pol.state_dict(), "decisions": steps, "minutes": mins}, run / "last.pt")
            if x + y <= best:
                best = x + y
                torch.save({"policy": pol.state_dict(), "decisions": steps, "minutes": mins}, run / "best.pt")
            if over:
                break


def report(drive, names):
    """Laps finished and how far off the fastest possible, normal and with 3% less grip; and a score, lower is better."""
    text, score = [], 0
    for grip in (1, 0.97):
        t = laps(drive, names, grip=grip * car.GRIP, quick=True)
        d = [x / optimum(k) - 1 for k, x in zip(names, t) if x]
        text.append(f"{len(d)}/{len(t)} {100 * np.mean(d) if d else float('nan'):4.1f}%")
        score += (sum(d) + 0.5 * (len(t) - len(d))) / len(t)
    return " low grip ".join(text), score


if __name__ == "__main__":
    if len(sys.argv) == 3:
        train(Path(sys.argv[1]), float(sys.argv[2]))
    else:
        print(__doc__)
