"""Improve a driver using the slope of the physics: which way to nudge each input to gain time, found by calculus.

  uv run polish.py RUN_DIR MINUTES [FROM.pt [TRACK]]   all practice tracks, or a practice session on just one;
                                                       keeps the best policy as RUN_DIR/best.pt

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


def edge(cars):
    """Room left between the car and the nearer white line (m); negative when over it."""
    left, right = cars.road.at(cars.k, cars.s, cars.road.left, cars.road.right)
    half = car.WIDTH / 2
    return torch.minimum(left - half - cars.x[:, 3], cars.x[:, 3] + right - half)


def close(room, near):
    """The cost of being near or over a white line: nothing until this near (m), a quarter of a point at the
    line, then steadily more."""
    depth = (near - room).clamp(min=0) / near
    return 0.25 * torch.where(depth < 1, depth * depth, 2 * depth - 1)


def session(run, minutes, start, track):
    """Practice on one track: settle in first, then go nearer the lines, look further ahead and take bigger
    steps."""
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
    pack = (
        cars(n)
        if cars
        else Cars(
            Road(
                [track] if track else own + [s for t in own for s in versions(t, VERSIONS)], mirror=not track
            ),
            n,
        )
    )
    pack.vary, pack.slack = True, SLACK
    pack.reset(torch.arange(n))
    pack.age = torch.randint(0, 750, (n,)).float()
    if not start:
        with torch.no_grad():
            pol.learn_scale(pack.see())
    old = copy.deepcopy(pol.vf)  # a slow copy of the judge, for steadiness
    ahead = lambda o: old(pol.norm(o))[..., 0]
    opt = torch.optim.Adam(pol.pi.parameters(), lr=lr, betas=(0.7, 0.95))
    vopt = torch.optim.Adam(pol.vf.parameters(), lr=1e-3)
    t0 = time.time()
    it = steps = next_test = 0
    best = 9e9
    goal = {k: optimum(k) for k in alone}
    log = open(run / "log.jsonl", "w")
    warm = warm if start else 0
    pace = []
    crashes = []
    while True:
        mins = (time.time() - t0) / 60
        over = mins >= minutes
        left = max(0, 1 - mins / minutes)
        if mins >= next_test or over:
            next_test = mins + max(every, minutes / 20)
            score = 0
            done = []
            for grip in (1, 0.97):
                times = laps(
                    lambda c: c.act(pol.steer(c.see())), alone, grip=grip * car.GRIP, quick=not track
                )
                done.append([x / goal[k] - 1 for k, x in zip(alone, times) if x])
                score += sum(done[-1]) + 0.5 * (len(times) - len(done[-1]))
            summary = lambda d: f"{len(d)}/{len(alone)} {100 * np.mean(d) if d else float('nan'):4.1f}%"
            print(
                f"{mins:5.1f} min {steps / 1e6:6.1f}M  "
                f"normal {summary(done[0])}  3% less grip {summary(done[1])}   "
                f"practice: {np.mean(pace[-50:]) if pace else 0:.1f} m/s, "
                f"off every {n * H * DT * len(pace[-50:]) / max(1, sum(crashes[-50:])):.0f} s",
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
        seen, rewards, ends, after, total = [], [], [], [], 0
        discount = torch.ones(n)
        warming = it < warm
        crashed = distance = 0
        with torch.set_grad_enabled(not warming):
            pack.x, pack.s, pack.pedal, pack.feel = (
                pack.x.detach(),
                pack.s.detach(),
                pack.pedal.detach(),
                pack.feel.detach(),
            )
            if cars:
                pack.look()
            obs = pack.see()
            for step in range(H):
                seen.append(obs.detach())
                action = pol.steer(obs)
                wide = (action.abs() - 1.1).clamp(min=0).square().sum(1)
                before = pack.x[:, 5]
                gain, off = pack.act(action + noise * torch.randn_like(action))
                room = edge(pack).clamp(min=-1.5)
                spinning = (pack.x[:, 1].abs() > 0.3 * pack.x[:, 0]) | (gain < 0) | (gain > 5)
                off = off | spinning  # beyond saving
                gain = gain.clamp(0, 5)
                reward = (
                    gain * 0.02
                    - close(room, near)
                    - (
                        touch * min(1, (1 - left) / 0.6) ** 2 * close(pack.sep.clamp(min=-1.0), 0.25)
                        - pack.bonus
                        if cars
                        else 0
                    )
                    - 0.002 * ((pack.x[:, 5] - before) / (DT * car.MAX_RATE)) ** 2
                    - off * 1.0
                )
                end = off | (pack.age >= 750)
                next_obs = pack.see()
                last = end | (step == H - 1)
                value = ahead(next_obs) * ~off
                total = total + (discount * (reward - 0.01 * wide + gamma * value * last)).sum()
                rewards.append(reward.detach())
                distance += float(gain.detach().mean())
                ends.append(end)
                after.append(value.detach())
                discount = torch.where(end, 1.0, discount * gamma)
                crashed += int(off.sum())
                if end.any():
                    pack.x, pack.s, pack.pedal, pack.feel, pack.grip = (
                        pack.x.clone(),
                        pack.s.clone(),
                        pack.pedal.clone(),
                        pack.feel.clone(),
                        pack.grip.clone(),
                    )
                    lost_cars = (off & (pack.age > 100)).nonzero()[:, 0]
                    pack.trouble = tuple(
                        torch.cat([a_, b[lost_cars]])[-4000:].detach()
                        for a_, b in zip(pack.trouble, (pack.k, pack.s))
                    )
                    pack.reset(end.nonzero()[:, 0])
                    next_obs = pack.see()
                obs = next_obs
        if not warming:
            opt.zero_grad()
            (-total / (n * H)).backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(pol.pi.parameters(), 0.5)
            opt.param_groups[0]["lr"] = lr * max(left, 0.02)
            if grad_norm.isfinite():
                opt.step()
            else:
                print("skipped a bad step")
        seen, targets = torch.cat(seen), [None] * H
        target = after[-1]  # what each place turned out to be worth
        for step in reversed(range(H)):
            following = (
                after[step]
                if step == H - 1
                else torch.where(ends[step], after[step], (1 - LAM) * after[step] + LAM * target)
            )
            target = rewards[step] + gamma * following
            targets[step] = target
        targets = torch.cat(targets)
        for _ in range(4):
            for batch in torch.randperm(len(seen)).split(4096):
                loss = (pol.value(seen[batch]) - targets[batch]).square().mean()
                vopt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pol.vf.parameters(), 1.0)
                vopt.step()
        with torch.no_grad():
            for slow, fast in zip(old.parameters(), pol.vf.parameters()):
                slow.lerp_(fast, 0.2)
        steps += n * H
        it += 1
        pace.append(distance / H / DT)
        crashes.append(crashed)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 4:
        session(Path(a[0]), float(a[1]), *a[2:])
    elif len(a) >= 2:
        train(Path(a[0]), float(a[1]), *a[2:3])
    else:
        print(__doc__)
