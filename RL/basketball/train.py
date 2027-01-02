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

# extra reward for a high arc: ball dropping in at 35 (none) to 50 degrees (full)
ARC = float(os.environ.get("ARC", 0))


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
    """Where a ball released at x with velocity v comes down. Returns reward, miss distance (m), clean
    basket."""
    disc = v[2] ** 2 - 2 * G * (HEIGHT - x[2])
    if disc <= 0:  # never reaches hoop height: reward throwing up and towards it
        top = x[2] + max(v[2], 0) ** 2 / (2 * G)
        miss = 3 + (HEIGHT - top)
        clean = False
        drop = 0
    else:
        t = (v[2] + np.sqrt(disc)) / G
        miss = float(np.hypot(*(x[:2] + v[:2] * t - hoop)))
        # a shallow ball sees a narrower hoop
        steep = np.sqrt(disc) / np.hypot(np.hypot(*v[:2]), np.sqrt(disc))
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
    shaken = p.copy()
    shaken[:14] += rng.normal(0, 0.01, 14)
    throw.KP = KP * rng.uniform(0.97, 1.03)
    factor = rng.uniform(0.97, 1.03)
    S.m.body_mass[S.ball], S.m.body_inertia[S.ball] = MASS * factor, INERTIA * factor
    # hold on to the latest release; earlier ones are read off the same swing
    shaken[15] = np.clip(shaken[15], 0.06, 0.58) + LATE[-1]
    result = S.run(shaken, 0.9)
    hoop = np.array([dist * np.cos(side), dist * np.sin(side)])
    r, miss, clean, drop = ODDS @ np.array([flight(x, v, hoop) for x, v in result["held"]], float)
    return r - 2.0 * (not result["upright"]), miss, clean, drop, result["upright"]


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
    round_ = 0
    with mp.get_context("spawn").Pool(WORKERS, init) as pool:
        while time.time() - t0 < secs:
            round_ += 1
            places = spots(rng, n)
            inputs = torch.tensor(features(places))
            with torch.no_grad():
                dist = torch.distributions.Normal(pi(inputs), logstd.exp())
                action = dist.sample()
                old_log_prob = dist.log_prob(action).sum(1)
            throws = MEAN + STD * action.numpy().astype(float)
            seeds = rng.integers(1 << 31, size=n)
            out = np.array(
                pool.map(shoot, [(throws[i], *places[i], int(seeds[i])) for i in range(n)], chunksize=8),
                float,
            )
            rewards = torch.tensor(out[:, 0], dtype=torch.float32)
            with torch.no_grad():
                adv = rewards - vf(inputs)[:, 0]
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            # the reward may have changed: let the value estimate catch up before changing the policy
            if start and round_ <= 3:
                for _ in range(300):
                    value_loss = (vf(inputs)[:, 0] - rewards).pow(2).mean()
                    opt.zero_grad()
                    value_loss.backward()
                    opt.step()
                adv = adv * 0
            for _ in range(12 if adv.abs().sum() > 0 else 0):
                for i in torch.randperm(n).split(96):
                    d = torch.distributions.Normal(pi(inputs[i]), logstd.exp())
                    ratio = (d.log_prob(action[i]).sum(1) - old_log_prob[i]).exp()
                    loss = (
                        -torch.min(ratio * adv[i], ratio.clamp(0.8, 1.2) * adv[i]).mean()
                        + 0.5 * (vf(inputs[i])[:, 0] - rewards[i]).pow(2).mean()
                    )
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([*pi.parameters(), *vf.parameters(), logstd], 1.0)
                    opt.step()
                with torch.no_grad():
                    d = torch.distributions.Normal(pi(inputs), logstd.exp())
                    log_ratio = d.log_prob(action).sum(1) - old_log_prob
                    if (log_ratio.exp() - 1 - log_ratio).mean() > 0.05:
                        break
            row = dict(
                round=round_,
                shots=base + round_ * n,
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
            if round_ % 5 == 0:
                save(round_, base + round_ * n)
        save(round_, base + round_ * n)


def policy(path):
    torch, pi, *_ = nets()
    d = torch.load(path)
    pi.load_state_dict(d["pi"])

    def choose(places):
        with torch.no_grad():
            return MEAN + STD * pi(torch.tensor(features(places))).numpy().astype(float)

    return choose, d["shots"]


def attempt(a):
    """One shot at the real hoop, rim and backboard included. Returns scored, upright."""
    p, dist, side, seed, noisy = a
    S.place(dist, side)
    shaken = p.copy()
    throw.KP = KP
    factor = 1
    if noisy:
        rng = np.random.default_rng(seed)
        shaken[15] += rng.normal(0, 0.004)
        shaken[:14] += rng.normal(0, 0.01, 14)
        throw.KP = KP * rng.uniform(0.97, 1.03)
        factor = rng.uniform(0.97, 1.03)
    S.m.body_mass[S.ball], S.m.body_inertia[S.ball] = MASS * factor, INERTIA * factor
    result = S.run(shaken, 3.0, None, (dist, HEIGHT))
    return result["scored"], result["upright"]


def test(run, n=240):
    files = sorted(run.glob("*.pt"))
    files = [files[i] for i in sorted({int(i) for i in np.linspace(0, len(files) - 1, 5)})]
    places = spots(np.random.default_rng(12345), n)  # not the training spots
    with mp.get_context("spawn").Pool(WORKERS, init) as pool:
        for path in files:
            choose, shots = policy(path)
            throws = choose(places)
            exact, shaky = [
                np.array(
                    pool.map(attempt, [(throws[i], *places[i], i, noisy) for i in range(n)], chunksize=8)
                )
                for noisy in (False, True)
            ]
            near = places[:, 0] < 3
            print(
                f"after {shots:6d} shots: scored {exact[:, 0].mean():4.0%}, "
                f"with small errors {shaky[:, 0].mean():4.0%} "
                f"(2-3 m {shaky[near, 0].mean():.0%}, 3-4 m {shaky[~near, 0].mean():.0%}), "
                f"upright {shaky[:, 1].mean():.0%}",
                flush=True,
            )


FILM = [(2.3, -10), (2.8, 8), (3.3, -5), (3.8, 12)]  # metres, degrees


def clip(a):
    """Film one stage at each spot (no added errors). Returns frames and results."""
    path, w, h = a
    choose, shots = policy(path)
    init()
    renderer = mujoco.Renderer(S.m, h, w)
    out = []
    side, back = mujoco.MjvCamera(), mujoco.MjvCamera()
    side.lookat[:] = [2.05, 0, 1.95]
    side.distance, side.elevation, side.azimuth = 7.0, -5, 105
    back.lookat[:] = [1.5, 0, 1.95]
    back.distance, back.elevation, back.azimuth = 5.6, -7, 0

    def shot(s):
        views = []
        for cam in (side, back):
            renderer.update_scene(s, cam)
            views.append(renderer.render().copy())
        return np.concatenate(views)

    for d, deg in FILM:
        place = np.array([[d, np.radians(deg)]])
        S.place(*place[0])
        frames = []
        result = S.run(
            choose(place)[0],
            3.0,
            lambda s, t: frames.append(shot(s)) if len(frames) < 150 and t > -0.75 else None,
            (d, HEIGHT),
        )
        frames += [frames[-1]] * (150 - len(frames))
        out.append((frames, result["scored"]))
    return shots, out


def film(run, video, w=480, h=440):  # side view on top, view from behind the robot below
    import subprocess

    files = sorted(run.glob("*.pt"))
    files = [files[0], files[max(1, len(files) // 4)], files[-1]]
    with mp.get_context("spawn").Pool(3) as pool:
        stages = pool.map(clip, [(p, w, h) for p in files])
    text = []
    for j, (shots, out) in enumerate(stages):
        style = f"fontsize=26:x={j * w + 16}"
        title = f"after {shots:,} shots".replace(",", "\\,", 1) if shots >= 1000 else "before practice"
        text.append(f"drawtext=text='{title}':{style}:fontcolor=white:y=14")
        for i, (_, ok) in enumerate(out):
            word, colour = ("SCORED", "0x55ee88") if ok else ("missed", "0xff8888")
            shown = f"between(t,{(i * 150 + 125) / 50},{((i + 1) * 150 - 1) / 50})"
            text.append(f"drawtext=text='{word}':{style}:fontcolor={colour}:y=48:enable='{shown}'")
    command = f"ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s {3 * w}x{2 * h} -r 50 -i -".split()
    command += ["-vf", ",".join(text), "-pix_fmt", "yuv420p", video]
    ffmpeg = subprocess.Popen(command, stdin=subprocess.PIPE)
    for i in range(len(FILM)):
        for k in range(150):
            ffmpeg.stdin.write(np.concatenate([out[i][0][k] for _, out in stages], 1).tobytes())
    ffmpeg.stdin.close()
    ffmpeg.wait()
    for shots, out in stages:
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
