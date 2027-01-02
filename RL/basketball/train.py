"""Learn to shoot from anywhere in an area, with reinforcement learning (PPO).

  uv run train.py train RUN_DIR SECONDS     practise; saves a checkpoint every few rounds
  uv run train.py film  RUN_DIR VIDEO.mp4   the first, a middle and the last stage at the same four spots
  FINE=1.5 uv run train.py more  RUN_DIR SECONDS FROM.pt   keep practising from a saved policy, with more weight on accuracy
  uv run train.py test  RUN_DIR             score every saved stage on new spots, with small errors added

The policy is told where the hoop is and picks one whole throw: 16 numbers (wind-up pose, end pose, swing time,
release time). It decides once per shot; it doesn't steer the arm during the swing.
"""

import json, multiprocessing as mp, os, sys, time
from pathlib import Path
import mujoco, numpy as np
import throw
from throw import G, MEAN, RIM, STD, Sim

BALL, HEIGHT = "full", 3.05
NEAR, FAR, SIDE = 2.0, 4.0, np.radians(15)  # practice area: distance (m) and angle to the side
WORKERS = int(os.environ.get("WORKERS", 6))
FINE = float(os.environ.get("FINE", 0))  # extra reward for landing within about 10 cm

ARC = float(
    os.environ.get("ARC", 0)
)  # extra reward for a high arc: ball dropping in at 35 (none) to 50 degrees (full)


def spots(rng, n):
    return np.stack([rng.uniform(NEAR, FAR, n), rng.uniform(-SIDE, SIDE, n)], 1)


def features(c):
    return np.stack([(c[:, 0] - 3) / 1, c[:, 1] / SIDE], 1).astype(np.float32)


def init():
    global S, KP, MASS, INERTIA
    S = Sim(BALL, 60.0, HEIGHT)  # hoop far away: practice throws are scored from the ball's flight
    KP, MASS, INERTIA = throw.KP.copy(), S.m.body_mass[S.ball], S.m.body_inertia[S.ball].copy()


LATE = np.arange(-5, 6) * throw.DT  # release up to 10 ms early or late
ODDS = np.exp(-((LATE / 0.004) ** 2) / 2)
ODDS /= ODDS.sum()  # typical timing error: 4 ms


def flight(x, v, hoop):
    """Where a ball released at x with velocity v comes down. Returns reward, miss distance (m), clean basket."""
    disc = v[2] ** 2 - 2 * G * (HEIGHT - x[2])
    if disc <= 0:  # never reaches hoop height: reward throwing up and towards it
        top = x[2] + max(v[2], 0) ** 2 / (2 * G)
        miss = 3 + (HEIGHT - top)
        clean = False
        drop = 0
    else:
        t = (v[2] + np.sqrt(disc)) / G
        miss = float(np.hypot(*(x[:2] + v[:2] * t - hoop)))
        steep = np.sqrt(disc) / np.hypot(
            np.hypot(*v[:2]), np.sqrt(disc)
        )  # a shallow ball sees a narrower hoop
        drop = np.degrees(np.arcsin(steep))
        clean = miss < RIM * steep - throw.BALLS[BALL][0]
    r = (
        -min(miss, 6) / 2
        + np.exp(-((miss / 0.25) ** 2))
        + FINE * np.exp(-((miss / 0.1) ** 2))
        + ARC * np.clip((drop - 35) / 15, 0, 1) * np.exp(-((miss / 0.4) ** 2))
        + 1.0 * clean
    )
    return r, miss, clean, drop


def shoot(a):
    """One throw with small random errors, averaged over releasing a little early or late.
    Returns reward, miss (m), clean basket, drop angle (degrees), upright."""
    p, dist, side, seed = a
    rng = np.random.default_rng(seed)
    q = p.copy()
    q[:14] += rng.normal(0, 0.01, 14)
    throw.KP = KP * rng.uniform(0.97, 1.03)
    f = rng.uniform(0.97, 1.03)
    S.m.body_mass[S.ball], S.m.body_inertia[S.ball] = MASS * f, INERTIA * f
    q[15] = (
        np.clip(q[15], 0.06, 0.58) + LATE[-1]
    )  # hold on to the latest release; earlier ones are read off the same swing
    o = S.run(q, 0.9)
    hoop = np.array([dist * np.cos(side), dist * np.sin(side)])
    r, miss, clean, drop = ODDS @ np.array([flight(x, v, hoop) for x, v in o["held"]], float)
    return r - 2.0 * (not o["upright"]), miss, clean, drop, o["upright"]


def nets():
    import torch, torch.nn as nn

    torch.manual_seed(0)
    torch.set_num_threads(1)
    mlp = lambda k: nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, k))
    pi, vf = mlp(16), mlp(1)
    with torch.no_grad():
        pi[-1].weight *= 0.01
        pi[-1].bias *= 0
    return torch, pi, vf, torch.nn.Parameter(torch.full((16,), -0.9))


def train(run, secs, n=384, start=None):
    torch, pi, vf, logstd = nets()
    base = 0
    if start:
        d = torch.load(start)
        pi.load_state_dict(d["pi"])
        base = d["shots"]
        logstd.data.copy_(d.get("logstd", torch.full((16,), -3.0)).clamp(min=-3.0))
        if "vf" in d:
            vf.load_state_dict(d["vf"])
    run.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    opt = torch.optim.Adam(
        [
            {"params": [*pi.parameters()], "lr": 1e-4 if start else 1e-3},
            {"params": [*vf.parameters()], "lr": 3e-3},
            {"params": [logstd], "lr": 5e-3},
        ]
    )
    save = lambda k, shots: torch.save(
        {"pi": pi.state_dict(), "vf": vf.state_dict(), "logstd": logstd.data, "shots": shots},
        run / f"{k:04d}.pt",
    )
    init()
    shoot((MEAN, 3.0, 0.0, 0))
    save(0, base)
    t0 = time.time()
    log = open(run / "log.jsonl", "w")
    k = 0
    with mp.get_context("spawn").Pool(WORKERS, init) as pool:
        while time.time() - t0 < secs:
            k += 1
            c = spots(rng, n)
            f = torch.tensor(features(c))
            with torch.no_grad():
                dist = torch.distributions.Normal(pi(f), logstd.exp())
                a = dist.sample()
                lp0 = dist.log_prob(a).sum(1)
            P = MEAN + STD * a.numpy().astype(float)
            seeds = rng.integers(1 << 31, size=n)
            out = np.array(
                pool.map(shoot, [(P[i], *c[i], int(seeds[i])) for i in range(n)], chunksize=8), float
            )
            R = torch.tensor(out[:, 0], dtype=torch.float32)
            with torch.no_grad():
                adv = R - vf(f)[:, 0]
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            if (
                start and k <= 3
            ):  # the reward may have changed: let the value estimate catch up before changing the policy
                for _ in range(300):
                    l = (vf(f)[:, 0] - R).pow(2).mean()
                    opt.zero_grad()
                    l.backward()
                    opt.step()
                adv = adv * 0
            for _ in range(12 if adv.abs().sum() > 0 else 0):
                for i in torch.randperm(n).split(96):
                    d = torch.distributions.Normal(pi(f[i]), logstd.exp())
                    ratio = (d.log_prob(a[i]).sum(1) - lp0[i]).exp()
                    loss = (
                        -torch.min(ratio * adv[i], ratio.clamp(0.8, 1.2) * adv[i]).mean()
                        + 0.5 * (vf(f[i])[:, 0] - R[i]).pow(2).mean()
                    )
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([*pi.parameters(), *vf.parameters(), logstd], 1.0)
                    opt.step()
                with torch.no_grad():
                    d = torch.distributions.Normal(pi(f), logstd.exp())
                    lr = d.log_prob(a).sum(1) - lp0
                    if (lr.exp() - 1 - lr).mean() > 0.05:
                        break
            row = dict(
                round=k,
                shots=base + k * n,
                reward=out[:, 0].mean(),
                miss=float(np.median(out[:, 1])),
                clean=out[:, 2].mean(),
                drop=np.median(out[:, 3]),
                upright=out[:, 4].mean(),
                explore=logstd.exp().mean().item(),
                secs=time.time() - t0,
            )
            log.write(json.dumps(row) + "\n")
            log.flush()
            if k % 5 == 0:
                save(k, base + k * n)
        save(k, base + k * n)


def policy(path):
    torch, pi, *_ = nets()
    d = torch.load(path)
    pi.load_state_dict(d["pi"])

    def f(c):
        with torch.no_grad():
            return MEAN + STD * pi(torch.tensor(features(c))).numpy().astype(float)

    return f, d["shots"]


def attempt(a):
    """One shot at the real hoop, rim and backboard included. Returns scored, upright."""
    p, dist, side, seed, noisy = a
    S.place(dist, side)
    q = p.copy()
    throw.KP = KP
    f = 1
    if noisy:
        rng = np.random.default_rng(seed)
        q[15] += rng.normal(0, 0.004)
        q[:14] += rng.normal(0, 0.01, 14)
        throw.KP = KP * rng.uniform(0.97, 1.03)
        f = rng.uniform(0.97, 1.03)
    S.m.body_mass[S.ball], S.m.body_inertia[S.ball] = MASS * f, INERTIA * f
    o = S.run(q, 3.0, None, (dist, HEIGHT))
    return o["scored"], o["upright"]


def test(run, n=240):
    files = sorted(run.glob("*.pt"))
    files = [files[i] for i in sorted({int(i) for i in np.linspace(0, len(files) - 1, 5)})]
    c = spots(np.random.default_rng(12345), n)  # not the training spots
    with mp.get_context("spawn").Pool(WORKERS, init) as pool:
        for p in files:
            f, shots = policy(p)
            P = f(c)
            r = [
                np.array(pool.map(attempt, [(P[i], *c[i], i, noisy) for i in range(n)], chunksize=8))
                for noisy in (False, True)
            ]
            near = c[:, 0] < 3
            print(
                f"after {shots:6d} shots: scored {r[0][:, 0].mean():4.0%}, with small errors {r[1][:, 0].mean():4.0%} "
                f"(2-3 m {r[1][near, 0].mean():.0%}, 3-4 m {r[1][~near, 0].mean():.0%}), upright {r[1][:, 1].mean():.0%}",
                flush=True,
            )


FILM = [(2.3, -10), (2.8, 8), (3.3, -5), (3.8, 12)]  # metres, degrees


def clip(a):
    """Film one stage at each spot (no added errors). Returns frames and results."""
    path, w, h = a
    f, shots = policy(path)
    init()
    r = mujoco.Renderer(S.m, h, w)
    out = []
    side, back = mujoco.MjvCamera(), mujoco.MjvCamera()
    side.lookat[:] = [2.05, 0, 1.95]
    side.distance, side.elevation, side.azimuth = 7.0, -5, 105
    back.lookat[:] = [1.5, 0, 1.95]
    back.distance, back.elevation, back.azimuth = 5.6, -7, 0

    def shot(s):
        v = []
        for cam in (side, back):
            r.update_scene(s, cam)
            v.append(r.render().copy())
        return np.concatenate(v)

    for d, deg in FILM:
        c = np.array([[d, np.radians(deg)]])
        S.place(*c[0])
        fr = []
        o = S.run(
            f(c)[0],
            3.0,
            lambda s, t: fr.append(shot(s)) if len(fr) < 150 and t > -0.75 else None,
            (d, HEIGHT),
        )
        fr += [fr[-1]] * (150 - len(fr))
        out.append((fr, o["scored"]))
    return shots, out


def film(run, video, w=480, h=440):  # side view on top, view from behind the robot below
    import subprocess

    files = sorted(run.glob("*.pt"))
    files = [files[0], files[max(1, len(files) // 4)], files[-1]]
    with mp.get_context("spawn").Pool(3) as pool:
        R = pool.map(clip, [(p, w, h) for p in files])
    text = []
    for j, (shots, out) in enumerate(R):
        text.append(
            f"drawtext=text='after {shots:,} shots':fontsize=26:fontcolor=white:x={j * w + 16}:y=14".replace(
                ",", "\\,", 1
            )
            if shots >= 1000
            else f"drawtext=text='before practice':fontsize=26:fontcolor=white:x={j * w + 16}:y=14"
        )
        for i, (_, ok) in enumerate(out):
            text.append(
                f"drawtext=text='{'SCORED' if ok else 'missed'}':fontsize=26:fontcolor={'0x55ee88' if ok else '0xff8888'}:x={j * w + 16}:y=48:enable='between(t,{(i * 150 + 125) / 50},{((i + 1) * 150 - 1) / 50})'"
            )
    p = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{3 * w}x{2 * h}",
            "-r",
            "50",
            "-i",
            "-",
            "-vf",
            ",".join(text),
            "-pix_fmt",
            "yuv420p",
            video,
        ],
        stdin=subprocess.PIPE,
    )
    for i in range(len(FILM)):
        for k in range(150):
            p.stdin.write(np.concatenate([out[i][0][k] for _, out in R], 1).tobytes())
    p.stdin.close()
    p.wait()
    for shots, out in R:
        print(f"after {shots} shots:", ["scored" if ok else "missed" for _, ok in out])


if __name__ == "__main__":
    mode, run = sys.argv[1], Path(sys.argv[2])
    if mode == "train":
        train(run, float(sys.argv[3]))
    elif mode == "more":
        train(run, float(sys.argv[3]), 768, sys.argv[4])  # bigger rounds, smaller steps
    elif mode == "film":
        film(run, sys.argv[3])
    else:
        test(run)
