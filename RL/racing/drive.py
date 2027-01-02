"""Learn to drive a lap as fast as possible, with reinforcement learning (PPO).

  uv run drive.py train RUN_DIR MINUTES [FROM.pt]   practise on 21 tracks; keeps the best policy as RUN_DIR/best.pt
  uv run drive.py test  POLICY.pt [TRACK ...]       lap times next to the LQR driver and the fastest possible lap

25 times a second the policy sees the car's motion, where it is between the white lines, and the next 300 m of road.
It answers with a steering angle and a pedal position. Nobody shows it a racing line.
"""

import json, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
import car
from best import OUT, first_guess
from track import CHECK, TEST, TRAIN, Track, VERSIONS, versions

DT, SUB = 0.04, 4  # seconds per decision, physics steps in each
AHEAD = torch.tensor(
    300 * np.linspace(0, 1, 30) ** 1.7, dtype=torch.float32
)  # where it looks (m): dense nearby
EDGES = AHEAD[::3]  # it sees the track's edges at fewer places
OBS, ACT = 10 + len(AHEAD) + 2 * len(EDGES), 2
GAMMA, LAM = 0.998, 0.97  # looks about 20 seconds ahead: a corner exit pays off all down the straight


class Road:
    """Several tracks end to end in flat arrays, so every car can be on a different one."""

    def __init__(self, names, mirror=False):
        self.tracks = [Track(n) for n in names]
        parts = []
        for t in self.tracks:
            v = first_guess(t, t.s)
            parts.append((t.kappa, t.left, t.right, v, t))
        if mirror:
            parts += [(-k, r, l, v, t) for k, l, r, v, t in parts]  # and a mirror image of each
        f = lambda i: torch.tensor(np.concatenate([p[i] for p in parts]), dtype=torch.float32)
        self.kappa, self.left, self.right, self.pace = f(0), f(1), f(2), f(3)
        self.count = torch.tensor([len(p[0]) for p in parts])
        self.start = torch.cumsum(self.count, 0) - self.count
        self.ds = torch.tensor([p[4].ds for p in parts], dtype=torch.float32)

    def at(self, k, s, *fields):
        """Fields at distance s (any shape with cars first) on each car's track k."""
        while k.dim() < s.dim():
            k = k[..., None]
        i = s / self.ds[k]
        j = i.floor()
        w = i - j
        j = j.long()
        n, o = self.count[k], self.start[k]
        a, b = o + j % n, o + (j + 1) % n
        return [torch.lerp(f[a], f[b], w) for f in fields]


class Cars:
    """n cars, each alone on its track. State: vx, vy, r, n, mu, delta (see car.py), and distance s."""

    def __init__(self, road, n, sub=SUB, grip=car.GRIP, seed=0):
        self.road, self.n, self.sub, self.grip = road, n, sub, torch.full((n,), float(grip))
        self.power = car.POWER
        self.drag = car.DRAG
        self.vary, self.slack = False, 0.0
        self.g = torch.Generator().manual_seed(seed)
        self.k = torch.zeros(n, dtype=torch.long)
        self.x = torch.zeros(n, 6)
        self.s = torch.zeros(n)
        self.pedal = torch.zeros(n)
        self.feel = torch.zeros(n, 2)
        self.age = torch.zeros(n)
        self.trouble = torch.zeros(0, dtype=torch.long), torch.zeros(0)  # where cars have gone off lately

    def reset(self, who):
        """Put these cars somewhere at random, at a speed that suits the place. Half start 1 to 6 seconds before a spot
        where a car went off lately, because hairpins are a small part of a lap but cause most of the trouble."""
        m = len(who)
        u = lambda: torch.rand(m, generator=self.g)
        road = self.road
        k = torch.randint(len(road.count), (m,), generator=self.g)
        s = u() * road.count[k] * road.ds[k]
        tk, ts = self.trouble
        if len(tk):
            j = torch.randint(len(tk), (m,), generator=self.g)
            back = ts[j].clone()
            wait = 1 + 5 * u()
            for _ in range(12):
                back = (
                    back
                    - road.at(tk[j], back % (road.count[tk[j]] * road.ds[tk[j]]), road.pace)[0] * wait / 12
                )
            hard = u() < 0.5
            k = torch.where(hard, tk[j], k)
            L = road.count[k] * road.ds[k]
            s = torch.where(hard, back % L, s)
        kap, l, r, v = road.at(k, s, road.kappa, road.left, road.right, road.pace)
        half = car.WIDTH / 2
        v = (v * (0.5 + 0.5 * u())).clamp(8, 85)
        n = -(r - half) + (l + r - 2 * half) * (0.1 + 0.8 * u())
        if self.vary:
            self.grip[who] = car.GRIP * (0.96 + 0.07 * u())  # a slightly different grip every time
        self.k[who], self.s[who] = k, s
        self.pedal[who] = 0
        self.feel[who] = 0
        self.age[who] = 0
        self.x[who] = torch.stack([v, 0 * v, kap * v, n, 0.1 * (u() - 0.5), car.WHEELBASE * kap], 1)

    def move(self, rate, pedal):
        """One decision's worth of driving. Returns metres gained along the lap and whether each car went off."""
        h = DT / self.sub
        x = list(self.x.unbind(1))
        s0, s = self.s, self.s
        half = car.WIDTH / 2
        road = self.road
        off = torch.zeros(self.n, dtype=torch.bool)
        for _ in range(self.sub):
            for step in (h / 2, h):  # midpoint rule: look half a step ahead, then take the step
                y, z = (x, s) if step < h else (y, z)
                (kap,) = road.at(self.k, z, road.kappa)
                safe = y[3] * 0.9 / (y[3] * kap).clamp(min=0.9)  # so cars already off don't blow up
                d, ds = car.derivatives(
                    y[0],
                    y[1],
                    y[2],
                    safe,
                    y[4],
                    y[5],
                    rate,
                    pedal,
                    kap,
                    torch,
                    self.grip,
                    self.power,
                    self.drag,
                )
                y, z = [a + step * b for a, b in zip(x, d)], s + step * ds
                y[0] = y[0].clamp(min=3)
            x, s = y, z
            l, r = road.at(self.k, s, road.left, road.right)
            off |= (
                (x[3] > l - half + self.slack)
                | (x[3] < half - r - self.slack)
                | (x[4].abs() > 1.2)
                | (x[0] < 4)
            )
            x[0] = x[0].clamp(min=3)
        self.feel = torch.stack(
            [d[0] - x[1] * x[2], d[1] + x[0] * x[2]], 1
        )  # the forces a driver would feel, which hint at the grip
        self.x, self.s, self.pedal = torch.stack(x, 1), s, pedal
        self.age += 1
        return s - s0, off

    def see(self):
        vx, vy, r, n, mu, delta = self.x.unbind(1)
        road = self.road
        half = car.WIDTH / 2
        (kap,) = road.at(self.k, self.s[:, None] + AHEAD, road.kappa)
        l, rr = road.at(self.k, self.s[:, None] + EDGES, road.left, road.right)
        own = torch.stack(
            [
                vx / 40 - 1,
                vy / 3,
                r,
                mu * 4,
                delta * 8,
                self.pedal,
                (l[:, 0] - half - n) / 4 - 1,
                (rr[:, 0] - half + n) / 4 - 1,
                *(self.feel / 15).unbind(1),
            ],
            1,
        )
        return torch.cat([own, (kap * 30).clamp(-3, 3), l / 4 - 1.5, rr / 4 - 1.5], 1)

    def act(self, a):
        """Turn the policy's two numbers into a steering rate and pedal. Full steer means less at speed."""
        v = self.x[:, 0]
        a = a.clamp(-1, 1)
        lock = (0.12 + 70 / v**2).clamp(max=car.MAX_STEER)
        rate = ((a[:, 0] * lock - self.x[:, 5]) / DT).clamp(-car.MAX_RATE, car.MAX_RATE)
        return self.move(rate, a[:, 1])


def mlp(out, gain, layers, obs=OBS):
    net = nn.Sequential(
        nn.Linear(obs, 256),
        nn.ELU(),
        *[m for _ in range(layers - 1) for m in (nn.Linear(256, 256), nn.ELU())],
        nn.Linear(256, out),
    )
    for m in net:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, 2**0.5)
            nn.init.zeros_(m.bias)
    with torch.no_grad():
        net[-1].weight *= gain
    return net


class Policy(nn.Module):
    def __init__(self, layers=2, obs=OBS):
        super().__init__()
        self.pi, self.vf = mlp(ACT, 0.01, layers, obs), mlp(1, 0.5, layers, obs)
        self.logstd = nn.Parameter(torch.full((ACT,), -0.7))
        self.register_buffer("mean", torch.zeros(obs))
        self.register_buffer("var", torch.ones(obs))
        self.register_buffer("count", torch.tensor(1e-4))

    def norm(self, o):
        return ((o - self.mean) / (self.var + 1e-4).sqrt()).clamp(-6, 6)  # every input on the same scale

    def learn_scale(self, o):
        m, v, n = o.mean(0), o.var(0), len(o)
        d = m - self.mean
        t = self.count + n
        self.var = (self.var * self.count + v * n + d * d * self.count * n / t) / t
        self.mean = self.mean + d * n / t
        self.count = t.clamp(max=5e7)

    def steer(self, o):
        return self.pi(self.norm(o))  # its best guess, no exploring

    def dist(self, o):
        return torch.distributions.Normal(self.steer(o), self.logstd.exp())

    def value(self, o):
        return self.vf(self.norm(o))[..., 0]


def load(path):
    w = torch.load(path, weights_only=True)["policy"]
    p = Policy(sum(k.startswith("pi.") and "weight" in k for k in w) - 1, len(w["mean"]))
    p.load_state_dict(w)
    return p


@torch.no_grad()
def laps(drive, names, sub=8, grip=car.GRIP, trace=False, quick=False):
    """A flying lap on each track: the second of two, with finer physics steps than in training. Returns seconds, or None if the car
    left the track, and the path of the timed lap if asked. quick times the first lap instead, for use during training."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # faster for so few cars
    road = Road(names)
    c = Cars(road, len(names), sub, grip)
    c.k = torch.arange(len(names))
    L = road.count * road.ds
    v = road.at(c.k, c.s, road.pace)[0] * 0.8
    c.x[:, 0] = v
    if hasattr(drive, "start"):
        c.x = drive.start.clone()  # the first lap isn't timed, so begin wherever suits
    alive = torch.ones(c.n, dtype=torch.bool)
    cross = torch.full((c.n, 3), float("nan"), dtype=torch.float64)
    path = []
    cross[:, 0] = 0
    last = 1 if quick else 2
    for i in range(int((200 if quick else 400) / DT)):
        if trace:
            path.append(torch.cat([torch.full((c.n, 1), i * DT), c.s[:, None], c.x, c.pedal[:, None]], 1))
        s0 = c.s.clone()
        gain, off = drive(c)
        alive &= ~off
        for m in (1, 2):
            hit = (s0 < m * L) & (c.s >= m * L) & alive
            cross[hit, m] = i * DT + ((m * L - s0) / (c.s - s0)).double()[hit] * DT
        if not (alive & cross[:, last].isnan()).any():
            break
    torch.set_num_threads(threads)
    t = [float(b - a) if b == b else None for a, b in cross[:, last - 1 : last + 1].tolist()]
    if not trace:
        return t
    return t, [
        np.array([p[j].tolist() for p in path if p[j, 1] >= L[j] and p[j, 1] <= 2 * L[j]]) for j in range(c.n)
    ]


def optimum(name):
    return float(np.load(OUT / f"{name}.npz")["lap"])


def train(run, minutes, start=None, n=1024, T=192, epochs=4, batch=16384, warm=80):
    torch.manual_seed(0)
    torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count())))
    run.mkdir(parents=True, exist_ok=True)
    pol = load(start) if start else Policy()
    # A driver that can already drive is improved gently: small noise, small steps, and never far from what it does now
    lr, top, noise, clip, calm, wild = (
        (3e-5, 3e-4, (0.012, 0.02), 0.1, 0.004, 0.01)
        if start
        else (3e-4, 1e-3, (0.02, 0.08), 0.2, 0.008, 0.02)
    )
    if start:
        pol.logstd.data[:] = np.log(0.035)
    own = [t for t in TRAIN if t not in CHECK]
    c = Cars(Road(own + [s for t in own for s in versions(t, VERSIONS)], mirror=True), n)
    c.vary = True
    c.reset(torch.arange(n))
    c.age = torch.randint(0, 1000, (n,)).float()
    actor = [*pol.pi.parameters(), pol.logstd]
    critic = [*pol.vf.parameters()]  # separate steps, so neither drowns the other
    opt, vopt = torch.optim.Adam(actor, lr=lr), torch.optim.Adam(critic, lr=1e-3)
    t0 = time.time()
    log = open(run / "log.jsonl", "w")
    best = 9e9
    it = steps = next_test = 0
    goal = {k: optimum(k) for k in TRAIN}
    while True:
        mins = (time.time() - t0) / 60
        over = mins >= minutes
        if mins >= next_test or over:  # choose by training tracks only: the test ones stay unseen
            next_test = mins + max(2, minutes / 20)
            score = 0
            done = []
            for grip in (1, 0.97):  # and by laps on a slightly slippery day too
                t = laps(lambda c: c.act(pol.steer(c.see())), TRAIN, SUB, grip * car.GRIP, quick=True)
                done.append([x / goal[k] - 1 for k, x in zip(TRAIN, t) if x])
                score += sum(done[-1]) + 0.5 * (len(t) - len(done[-1]))
            wet, done = done[1], done[0]
            print(
                f"{mins:5.1f} min  {steps / 1e6:6.1f}M decisions  finished {len(done)}/{len(t)}, {len(wet)}/{len(t)} with 3% less grip  "
                f"{100 * np.mean(done) if done else float('nan'):5.1f}% slower than possible",
                flush=True,
            )
            state = {"policy": pol.state_dict(), "decisions": steps, "minutes": mins}
            torch.save(state, run / f"{it:05d}.pt")
            if score <= best:
                best = score
                torch.save(state, run / "best.pt")
            log.write(
                json.dumps(
                    {
                        "min": mins,
                        "decisions": steps,
                        "finished": len(done),
                        "finished_low_grip": len(wet),
                        "of": len(t),
                        "slower": float(np.mean(done)) if done else None,
                        "lr": lr,
                        "std": pol.logstd.exp().tolist(),
                    }
                )
                + "\n"
            )
            log.flush()
            if over:
                break
        left = max(0, 1 - mins / minutes)
        O, A, R, D, V, P = [], [], [], [], [], []
        with torch.no_grad():
            o = c.see()  # the scale stays put while a batch is gathered and learnt from
            pol.learn_scale(o)
            for _ in range(T):
                d = pol.dist(o)
                a = d.sample()
                v = pol.value(o)
                before = c.x[:, 5].clone()
                gain, off = c.act(a)
                late = c.age >= 1000
                r = gain * 0.02 - off * 1.0 - 0.002 * ((c.x[:, 5] - before) / (DT * car.MAX_RATE)) ** 2
                nxt = c.see()
                if late.any():
                    r = r + GAMMA * pol.value(nxt) * (late & ~off)  # out of time, not out of road
                O.append(o)
                A.append(a)
                P.append(d.log_prob(a).sum(1))
                V.append(v)
                R.append(r)
                end = off | late
                D.append(end)
                who = end.nonzero()[:, 0]
                lost = off.nonzero()[:, 0]
                c.trouble = tuple(torch.cat([a, b[lost]])[-4000:] for a, b in zip(c.trouble, (c.k, c.s)))
                if len(who):
                    c.reset(who)
                    nxt = c.see()
                o = nxt
            V.append(pol.value(o))
            adv = torch.zeros(n)
            G = [None] * T
            for i in reversed(range(T)):
                keep = (~D[i]).float()
                adv = R[i] + GAMMA * V[i + 1] * keep - V[i] + GAMMA * LAM * keep * adv
                G[i] = adv
        O, A, P, G, V = (torch.cat(x) for x in (O, A, P, G, V[:T]))
        ret = G + V
        G = (G - G.mean()) / (G.std() + 1e-6)
        steps += n * T
        it += 1
        for g in vopt.param_groups:
            g["lr"] = 1e-3 * max(left, 0.1)
        warming = start and it <= warm
        far = False  # after a change of reward, first only relearn what places are worth
        for _ in range(epochs):
            kls = []
            for i in torch.randperm(len(O)).split(batch):
                vloss = nn.functional.smooth_l1_loss(pol.value(O[i]), ret[i])
                vopt.zero_grad()
                vloss.backward()
                nn.utils.clip_grad_norm_(critic, 1.0)
                vopt.step()
                if warming or far:
                    continue
                d = pol.dist(O[i])
                lp = d.log_prob(A[i]).sum(1)
                q = (lp - P[i]).exp()
                loss = (
                    -torch.min(q * G[i], q.clamp(1 - clip, 1 + clip) * G[i]).mean()
                    - (0 if start else 2e-3) * left * d.entropy().sum(1).mean()
                )
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor, 1.0)
                opt.step()
                pol.logstd.data.clamp_(
                    np.log(noise[0] + noise[1] * left**2), 0
                )  # keep exploring, less and less
                kls.append(float((q - 1 - (lp - P[i])).detach().mean()))
            if not kls:
                continue
            kl = np.mean(kls)
            lr = min(top, lr * 1.05) if kl < calm else max(5e-6, lr / 1.3) if kl > wild else lr
            for g in opt.param_groups:
                g["lr"] = lr * max(left, 0.1)
            far = kl > 2 * wild  # changed enough for one batch


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["train"]:
        train(Path(a[1]), float(a[2]), *a[3:4])
    elif a[:1] == ["test"]:
        from compare import table

        table([a[1]], a[2:] or TEST)
    else:
        print(__doc__)
