"""Improve a driver using the slope of the physics: which way to nudge each input to gain time, found by calculus.

  uv run polish.py RUN_DIR MINUTES [FROM.pt [TRACK]]   all practice tracks, or a practice session on just one; keeps the best policy as RUN_DIR/best.pt

drive.py learns by trial and error: try something slightly different, see if it went better. But the simulator is made
of smooth formulas, so PyTorch can work backwards through two seconds of driving and say exactly how every steering and
pedal decision changed the distance covered. A second network judges what comes after those two seconds (this is
"short-horizon actor-critic", Xu et al. 2022). Nobody shows it a racing line here either.
"""

import copy, json, os, sys, time
from pathlib import Path
import numpy as np, torch
import car
from drive import DT, SUB, Cars, Policy, Road, laps, load, optimum
from track import CHECK, TRAIN, VERSIONS, versions

LAM = 0.95
SLACK = 1.0  # practice runs end this far over the line (m)


def edge(c):
    """Room left between the car and the nearer white line (m); negative when over it."""
    l, r = c.road.at(c.k, c.s, c.road.left, c.road.right)
    half = car.WIDTH / 2
    return torch.minimum(l - half - c.x[:, 3], c.x[:, 3] + r - half)


def close(room, near):
    """The cost of being near or over a white line: nothing until this near (m), a quarter of a point at the line, then steadily more."""
    x = (near - room).clamp(min=0) / near
    return 0.25 * torch.where(x < 1, x * x, 2 * x - 1)


def session(run, minutes, start, track):
    """Practice on one track: settle in first, then go nearer the lines, look further ahead and take bigger steps."""
    train(run / "first", minutes * 0.45, start, track)
    train(run, minutes * 0.55, run / "first" / "last.pt", track, lr=4e-4, near=0.15, gamma=0.998)


def train(
    run,
    minutes,
    start=None,
    track=None,
    n=1024,
    H=48,
    noise=0.03,
    lr=2e-4,
    near=0.4,
    gamma=0.995,
    cars=None,
    exam=None,
    warm=150,
    every=2,
    touch=0.0,
):
    """cars and exam swap in another kind of practice and test (see duel.py). touch is
    what touching costs: nothing at first, then more and more until 60% of the way through."""
    alone = [track] if track else TRAIN
    torch.manual_seed(0)
    torch.set_flush_denormal(True)
    torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count())))
    run.mkdir(parents=True, exist_ok=True)
    pol = start if isinstance(start, Policy) else load(start) if start else Policy(3)
    own = [t for t in TRAIN if t not in CHECK]
    c = (
        cars(n)
        if cars
        else Cars(
            Road(
                [track] if track else own + [s for t in own for s in versions(t, VERSIONS)], mirror=not track
            ),
            n,
        )
    )
    c.vary, c.slack = True, SLACK
    c.reset(torch.arange(n))
    c.age = torch.randint(0, 750, (n,)).float()
    if not start:
        with torch.no_grad():
            pol.learn_scale(c.see())
    old = copy.deepcopy(pol.vf)
    ahead = lambda o: old(pol.norm(o))[..., 0]  # a slow copy of the judge, for steadiness
    opt = torch.optim.Adam(pol.pi.parameters(), lr=lr, betas=(0.7, 0.95))
    vopt = torch.optim.Adam(pol.vf.parameters(), lr=1e-3)
    t0 = time.time()
    it = steps = next_test = lost = 0
    best = 9e9
    goal = {k: optimum(k) for k in alone}
    log = open(run / "log.jsonl", "w")
    warm = warm if start else 0
    pace = []
    size = []
    while True:
        mins = (time.time() - t0) / 60
        over = mins >= minutes
        left = max(0, 1 - mins / minutes)
        if mins >= next_test or over:
            next_test = mins + max(every, minutes / 20)
            score = 0
            done = []
            for grip in (1, 0.97):
                t = laps(lambda c: c.act(pol.steer(c.see())), alone, grip=grip * car.GRIP, quick=not track)
                done.append([x / goal[k] - 1 for k, x in zip(alone, t) if x])
                score += sum(done[-1]) + 0.5 * (len(t) - len(done[-1]))
            f = lambda d: f"{len(d)}/{len(alone)} {100 * np.mean(d) if d else float('nan'):4.1f}%"
            print(
                f"{mins:5.1f} min {steps / 1e6:6.1f}M  normal {f(done[0])}  3% less grip {f(done[1])}   practice: {np.mean(pace[-50:]) if pace else 0:.1f} m/s, off every {n * H * DT * len(pace[-50:]) / max(1, sum(size[-50:])):.0f} s",
                flush=True,
            )
            if exam:
                score = score / len(alone) + exam(pol)
            state = {"policy": pol.state_dict(), "decisions": steps, "minutes": mins}
            torch.save(state, run / "last.pt")
            if exam:
                torch.save(state, run / f"{mins:03.0f}.pt")
            if score <= best:
                best = score
                torch.save(state, run / "best.pt")
            log.write(
                json.dumps(
                    {
                        "min": mins,
                        "decisions": steps,
                        "finished": len(done[0]),
                        "finished_low_grip": len(done[1]),
                        "of": len(alone),
                        "slower": float(np.mean(done[0])) if done[0] else None,
                    }
                )
                + "\n"
            )
            log.flush()
            if over:
                break
        O, R, D, N, total = [], [], [], [], 0
        disc = torch.ones(n)
        warming = it < warm
        crashed = run_ = 0
        with torch.set_grad_enabled(not warming):
            c.x, c.s, c.pedal, c.feel = c.x.detach(), c.s.detach(), c.pedal.detach(), c.feel.detach()
            if cars:
                c.look()
            o = c.see()
            for i in range(H):
                O.append(o.detach())
                a = pol.steer(o)
                wide = (a.abs() - 1.1).clamp(min=0).square().sum(1)
                before = c.x[:, 5]
                gain, off = c.act(a + noise * torch.randn_like(a))
                room = edge(c).clamp(min=-1.5)
                off = off | (c.x[:, 1].abs() > 0.3 * c.x[:, 0]) | (gain < 0) | (gain > 5)
                gain = gain.clamp(0, 5)  # spinning: beyond saving
                r = (
                    gain * 0.02
                    - close(room, near)
                    - (
                        touch * min(1, (1 - left) / 0.6) ** 2 * close(c.sep.clamp(min=-1.0), 0.25) - c.bonus
                        if cars
                        else 0
                    )
                    - 0.002 * ((c.x[:, 5] - before) / (DT * car.MAX_RATE)) ** 2
                    - off * 1.0
                )
                end = off | (c.age >= 750)
                nxt = c.see()
                last = end | (i == H - 1)
                v = ahead(nxt) * ~off
                total = total + (disc * (r - 0.01 * wide + gamma * v * last)).sum()
                R.append(r.detach())
                run_ += float(gain.detach().mean())
                D.append(end)
                N.append(v.detach())
                disc = torch.where(end, 1.0, disc * gamma)
                crashed += int(off.sum())
                if end.any():
                    c.x, c.s, c.pedal, c.feel, c.grip = (
                        c.x.clone(),
                        c.s.clone(),
                        c.pedal.clone(),
                        c.feel.clone(),
                        c.grip.clone(),
                    )
                    w = (off & (c.age > 100)).nonzero()[:, 0]
                    c.trouble = tuple(
                        torch.cat([a_, b[w]])[-4000:].detach() for a_, b in zip(c.trouble, (c.k, c.s))
                    )
                    c.reset(end.nonzero()[:, 0])
                    nxt = c.see()
                o = nxt
        if not warming:
            opt.zero_grad()
            (-total / (n * H)).backward()
            g = torch.nn.utils.clip_grad_norm_(pol.pi.parameters(), 0.5)
            opt.param_groups[0]["lr"] = lr * max(left, 0.02)
            if g.isfinite():
                opt.step()
            else:
                print("skipped a bad step")
        O, G = torch.cat(O), [None] * H
        ret = N[-1]  # what each place turned out to be worth
        for i in reversed(range(H)):
            nx = N[i] if i == H - 1 else torch.where(D[i], N[i], (1 - LAM) * N[i] + LAM * ret)
            ret = R[i] + gamma * nx
            G[i] = ret
        G = torch.cat(G)
        for _ in range(4):
            for j in torch.randperm(len(O)).split(4096):
                l = (pol.value(O[j]) - G[j]).square().mean()
                vopt.zero_grad()
                l.backward()
                torch.nn.utils.clip_grad_norm_(pol.vf.parameters(), 1.0)
                vopt.step()
        with torch.no_grad():
            for p, q in zip(old.parameters(), pol.vf.parameters()):
                p.lerp_(q, 0.2)
        steps += n * H
        it += 1
        pace.append(run_ / H / DT)
        size.append(crashed)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 4:
        session(Path(a[0]), float(a[1]), *a[2:])
    elif len(a) >= 2:
        train(Path(a[0]), float(a[1]), *a[2:3])
    else:
        print(__doc__)
