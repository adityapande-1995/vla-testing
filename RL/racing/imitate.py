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


def place(cars, teacher, who, random):
    """Put these cars anywhere on the plan, slightly off it."""
    count = len(who)
    if not count:
        return
    k = torch.multinomial(teacher.count.float(), count, replacement=True, generator=cars.g)
    s = random(count) * teacher.count[k] * teacher.h[k]
    x, controls = teacher.at(k, s, teacher.x, teacher.u)
    cars.k[who], cars.s[who], cars.pedal[who], cars.feel[who], cars.age[who] = (
        k,
        s,
        controls[:, 1].clamp(-1, 1),
        0,
        0,
    )
    cars.x[who] = x + torch.randn(count, 6, generator=cars.g) * FAR * 0.08
    cars.grip[who] = car.GRIP * (0.96 + 0.07 * random(count))


def answer(cars, teacher):
    """The teacher's steering and pedal here, as the two numbers the policy would give."""
    rate, pedal = teacher.control(cars)
    lock = (0.12 + 70 / cars.x[:, 0] ** 2).clamp(max=car.MAX_STEER)
    return torch.stack([((cars.x[:, 5] + DT * rate) / lock).clamp(-1, 1), pedal], 1)


def miss(given, want):
    """How wrong an answer is. A little past full throttle, brake or lock is as good as full."""
    clipped = torch.where(want >= 0.999, given.clamp(max=1), given)
    clipped = torch.where(want <= -0.999, clipped.clamp(min=-1), clipped)
    return torch.nn.functional.smooth_l1_loss(clipped, want, beta=0.02, reduction="none") @ torch.tensor(
        [4.0, 1.0]
    ) + (given.abs() - 1.2).clamp(min=0).sum(1)


def train(run, minutes, n=1024, T=48, size=5_000_000, batch=4096):
    torch.manual_seed(0)
    run.mkdir(parents=True, exist_ok=True)
    own = [t for t in TRAIN if t not in CHECK]
    names = planned(own + [s for t in own for s in versions(t, VERSIONS)])
    print(len(names), "tracks, and their mirror images", flush=True)
    teacher = Lqr(names, mirror=True)
    cars = Cars(Road(names, mirror=True), n)
    pol = Policy(3)
    random = lambda m: torch.rand(m, generator=cars.g)
    for t, to in ((own, "practice"), (CHECK, "new")):
        print("teacher,", to, "tracks:", report(Lqr(t), t)[0])
    place(cars, teacher, torch.arange(n), random)
    opt = torch.optim.Adam(pol.pi.parameters(), lr=1e-3)
    inputs, answers = torch.zeros(size, pol.mean.numel()), torch.zeros(size, 2)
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
                obs = cars.see()
                want = answer(cars, teacher)
                keep = cars.age > 0  # a car just placed has felt no forces yet
                count = int(keep.sum())
                index = torch.arange(at, at + count) % size
                inputs[index], answers[index] = obs[keep], want[keep]
                at = (at + count) % size
                have = min(have + count, size)
                if it == 0 and count:
                    pol.learn_scale(obs[keep])
                a = pol.steer(obs) + 0.03 * torch.randn(n, 2) if it else want
                a = torch.where((random(n) < lead)[:, None], want, a)
                _, off = cars.act(a)
                far = off | (teacher.error(cars).abs() > FAR).any(1)
                lost += int(far.sum())
                place(cars, teacher, (far | (cars.age > 750)).nonzero()[:, 0], random)
            if it == 0:
                pol.count.fill_(5e6)
        steps += n * T
        it += 1
        opt.param_groups[0]["lr"] = 1.5e-3 * max(left**1.5, 0.01)
        for _ in range(40):
            index = torch.randint(have, (batch,))
            loss = miss(pol.steer(inputs[index]), answers[index]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if mins >= next_test or over:
            next_test = mins + minutes / 15
            (a, x), (b, y) = [report(lambda c: c.act(pol.steer(c.see())), t) for t in (own, CHECK)]
            print(
                f"{mins:5.1f} min  {steps / 1e6:5.1f}M  loss {loss.item():.4f}  "
                f"strays every {n * T * DT * (it - seen) / max(lost, 1):5.0f} s   practice {a}   new {b}",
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
    """Laps finished and how far off the fastest possible, normal and with 3% less grip; and a score, lower is
    better."""
    text, score = [], 0
    for grip in (1, 0.97):
        times = laps(drive, names, grip=grip * car.GRIP, quick=True)
        slower = [x / optimum(k) - 1 for k, x in zip(names, times) if x]
        text.append(f"{len(slower)}/{len(times)} {100 * np.mean(slower) if slower else float('nan'):4.1f}%")
        score += (sum(slower) + 0.5 * (len(times) - len(slower))) / len(times)
    return " low grip ".join(text), score


if __name__ == "__main__":
    if len(sys.argv) == 3:
        train(Path(sys.argv[1]), float(sys.argv[2]))
    else:
        print(__doc__)
