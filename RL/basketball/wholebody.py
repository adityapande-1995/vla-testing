"""Learn to shoot with the whole body: 29 joints, 50 decisions a second, and the robot chooses when to let go.

  uv run wholebody.py train RUN_DIR SECONDS [ROBOTS] [FROM.pt]    needs an NVIDIA GPU to be useful
  uv run wholebody.py polish RUN_DIR SECONDS ROBOTS FROM.pt      final stage: little random wobble, small steps
  uv run wholebody.py tune  RUN_DIR SECONDS ROBOTS FROM.pt        continue on a CPU, with the detailed body shape
  uv run wholebody.py test  POLICY.pt [SHOTS] [SEED]                             score it in ordinary MuJoCo, with the real hoop
  uv run wholebody.py film  POLICY.pt VIDEO.mp4
"""

import json, os, sys, time
from pathlib import Path
import mujoco, numpy as np, torch, torch.nn as nn
import throw
from throw import BALLS, G, KD, KP, Q0, RIM, VMAX

HEIGHT, NEAR, FAR, SIDE, BALL = 3.05, 2.0, 4.0, np.radians(15), "full"
STEP, STEPS = 0.02, 120  # seconds per decision, decisions per attempt (2.4 s)
FIRST, LAST = 25, 70  # it may let go between 0.5 and 1.4 s; after that the ball is released anyway
SCALE = np.array(
    [0.35] * 12 + [0.25] * 3 + [0.6] * 14
)  # how far (rad) an output of 1 moves each joint's target
R0 = BALLS[BALL][0]
NOBS, NACT = 106, 30
FORM = 0.08  # points per decision for matching the form exactly
REF = None  # optional form to copy: joint angles for every decision, (STEPS+1, 29)
CARE = np.array([0.5] * 12 + [1.0] * 3 + [1.0] * 7 + [1.0] * 4 + [0.15] * 3)
CARE /= CARE.sum()  # how much each joint counts; the shooting wrist is freer


def use_form(ref, first, last):
    """Copy a form: outputs become corrections to it, and staying close to it earns points."""
    global REF, FIRST, LAST
    REF, FIRST, LAST = np.asarray(ref, np.float32), int(first), int(last)


def observe(qpos, qvel, bq, bv, qa, va, act, k, held, hoop, q0):
    """What the policy sees, for n robots. Hoop position is relative to where the robot stands and faces."""
    n = len(qpos)
    w, x, y, z = qpos[:, 3:7].unbind(1)
    Rm = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        1,
    ).view(n, 3, 3)
    body = lambda v: torch.einsum("nji,nj->ni", Rm, v)
    top = torch.stack([hoop[:, 0] - qpos[:, 0], hoop[:, 1] - qpos[:, 1], HEIGHT - qpos[:, 2]], 1)
    return torch.cat(
        [
            Rm[:, 2],
            body(qvel[:, :3]),
            qvel[:, 3:6] * 0.25,
            qpos[:, 2:3],
            qpos[:, qa] - q0,
            qvel[:, va] * 0.05,
            act,
            (k / 50.0)[:, None],
            held.float()[:, None],
            body(top) * 0.5,
            body(qpos[:, bq : bq + 3] - qpos[:, :3]) * held[:, None],
        ],
        1,
    ), Rm[:, 2, 2]


def flight(x, v, hoop):
    """Reward, miss (m), clean basket and drop angle for balls released at x with velocity v."""
    disc = v[..., 2] ** 2 - 2 * G * (HEIGHT - x[..., 2])
    ok = disc > 1e-6
    s = disc.clamp(min=1e-6).sqrt()
    t = (v[..., 2] + s) / G
    miss = torch.where(
        ok,
        (x[..., :2] + v[..., :2] * t[..., None] - hoop).norm(dim=-1),
        3 + HEIGHT - x[..., 2] - v[..., 2].clamp(min=0) ** 2 / (2 * G),
    )
    steep = s / (v[..., :2].norm(dim=-1) ** 2 + s * s).sqrt()
    drop = torch.where(ok, torch.rad2deg(torch.asin(steep.clamp(max=1))), 0 * s)
    clean = (ok & (miss < RIM * steep - R0)).float()
    r = (
        -miss.clamp(max=6) / 2
        + torch.exp(-((miss / 0.8) ** 2))
        + torch.exp(-((miss / 0.25) ** 2))
        + 1.5 * torch.exp(-((miss / 0.1) ** 2))
        + 0.5 * ((drop - 35) / 15).clamp(0, 1) * torch.exp(-((miss / 0.4) ** 2))
        + clean
    )
    return r, miss, clean, drop


class Env:
    def __init__(self, n, dev, detailed=False):
        import batch, mujoco_warp as mjw, warp as wp

        wp.config.quiet = True
        self.detailed = detailed
        self.fine = batch.FINE
        self.b = B = batch.Detailed(n) if detailed else batch.Batch(n, dev)
        m = B.mj
        self.n, self.dev = n, dev
        T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
        j = m.actuator_trnid[:29, 0]
        L = lambda a: torch.tensor(np.asarray(a), dtype=torch.long, device=dev)
        self.qa, self.va = L(m.jnt_qposadr[j]), L(m.jnt_dofadr[j])
        self.ball = m.body("ball").id
        f = m.body_jntadr[self.ball]
        self.bq, self.bv = int(m.jnt_qposadr[f]), int(m.jnt_dofadr[f])
        self.lo, self.hi = T(m.jnt_range[j, 0]), T(m.jnt_range[j, 1])
        self.q0, self.scale, self.vmax = T(Q0), T(SCALE), T(VMAX)
        self.ref = T(REF if REF is not None else np.tile(Q0, (STEPS + 1, 1)))
        self.care = T(CARE)
        self.s0 = T(B.d0.qpos)
        if detailed:
            self.eq, self.warm, self.force = B.eq, torch.zeros(n, 1), B.force
        else:
            g = lambda k: wp.to_torch(getattr(B.d, k))
            self.eq, self.warm, self.force = g("eq_active"), g("qacc_warmstart"), g("actuator_force")
            with wp.ScopedDevice(dev):  # a different ball weight for each robot
                for k in ("body_mass", "body_inertia"):
                    a = getattr(B.m, k)
                    t = wp.to_torch(a)[:1]
                    setattr(
                        B.m,
                        k,
                        wp.clone(wp.from_torch(t.repeat(n, *[1] * (t.ndim - 1)).contiguous(), dtype=a.dtype)),
                    )
                self.mass, self.inertia = wp.to_torch(B.m.body_mass), wp.to_torch(B.m.body_inertia)
                self.mass0, self.inertia0 = (
                    self.mass[0, self.ball].clone(),
                    self.inertia[0, self.ball].clone(),
                )
                with wp.ScopedCapture() as c:
                    mjw.step(B.m, B.d)
                B.graph = getattr(c, "graph", None)
        name = [m.body(b).name for b in m.geom_bodyid]
        robot = m.body_rootid[m.geom_bodyid] == m.body("pelvis").id
        mover = np.array([x == "ball" or any(k in x for k in ("elbow", "wrist", "hand")) for x in name])
        self.mover, self.rest = (torch.tensor(x, device=dev) for x in (mover, robot & ~mover))
        z = lambda *s: torch.zeros(n, *s, device=dev)
        self.k, self.act, self.held, self.hoop, self.gain, self.off, self.free = (
            z(),
            z(NACT),
            z().bool(),
            z(2),
            z(1),
            z(29),
            z(),
        )
        self.reset(torch.ones(n, dtype=torch.bool, device=dev))

    def reset(self, d):
        c = int(d.sum())
        if not c:
            return
        r = lambda *s: torch.rand(c, *s, device=self.dev)
        B = self.b
        q = self.s0.repeat(c, 1)
        q[:, self.qa[:12]] += 0.04 * (r(12) - 0.5)
        B.qpos[d] = q
        B.qvel[d] = 0
        self.warm[d] = 0
        self.eq[d] = True
        a, s = NEAR + (FAR - NEAR) * r(), SIDE * (2 * r() - 1)
        self.hoop[d] = torch.stack([a * torch.cos(s), a * torch.sin(s)], 1)
        self.k[d] = 0
        self.act[d] = 0
        self.held[d] = True
        self.free[d] = 0
        self.gain[d] = 0.97 + 0.06 * r(1)
        self.off[d] = 0.01 * torch.randn(c, 29, device=self.dev)
        f = 0.97 + 0.06 * r()
        if self.detailed:
            B.mass[d] = f[:, None]
        else:
            self.mass[d, self.ball] = self.mass0 * f
            self.inertia[d, self.ball] = self.inertia0 * f[:, None]

    def touches(self):
        """How many places the ball or an arm is touching the rest of the body, for each robot."""
        if self.detailed:
            return self.b.touch[:, 0]
        import warp as wp

        c = self.b.d.contact
        g, dist, world = wp.to_torch(c.geom).long(), wp.to_torch(c.dist), wp.to_torch(c.worldid).long()
        x, y = g[:, 0].clamp(min=0), g[:, 1].clamp(min=0)
        live = torch.arange(len(dist), device=self.dev) < wp.to_torch(self.b.d.nacon)[0]
        hit = live & (dist < 0) & ((self.mover[x] & self.rest[y]) | (self.mover[y] & self.rest[x]))
        return torch.zeros(self.n, device=self.dev).index_add_(0, world.clamp(0, self.n - 1), hit.float())

    def obs(self):
        o, self.up = observe(
            self.b.qpos,
            self.b.qvel,
            self.bq,
            self.bv,
            self.qa,
            self.va,
            self.act,
            self.k,
            self.held,
            self.hoop,
            self.q0,
        )
        return o

    def step(self, a):
        B = self.b
        go = self.held & (((a[:, 29] > 1.5) & (self.k >= FIRST)) | (self.k >= LAST))
        q = B.qpos[:, self.qa]
        tgt = (
            torch.minimum(
                torch.maximum(
                    self.ref[(self.k + 1).long().clamp(max=STEPS)] + self.scale * a[:, :29], self.lo
                ),
                self.hi,
            )
            + self.off
        )
        ball = lambda: (B.qpos[:, self.bq : self.bq + 3].clone(), B.qvel[:, self.bv : self.bv + 3].clone())
        path = [ball()]
        pen = 0
        for i in range(5):
            for _ in range(self.fine):
                q = B.qpos[:, self.qa]
                B.ctrl[:, :29] = q + self.gain * (tgt - q)
                B.physics()
            if i < 4:
                path.append(ball())
            if i == 3:
                self.eq[go] = (
                    # shots count as let go 8 ms after the decision, as in Player; held 8 ms longer here so both sides are known
                    False
                )
        r, miss, clean, drop = flight(
            torch.stack([p for p, _ in path]), torch.stack([v for _, v in path]), self.hoop
        )
        if REF is not None:  # a form should also let go high, above the head, on shots that land close
            high = ((torch.stack([p[:, 2] for p, _ in path]) - 1.15) / 0.35).clamp(0, 1)
            r = r + 1.25 * high * (torch.exp(-((miss / 0.6) ** 2)) + torch.exp(-((miss / 0.15) ** 2)))
        w = torch.exp(-(torch.tensor([2.0, 1.0, 0.0, 1.0, 2.0], device=self.dev) ** 2) / 2)
        w = w / w.sum()
        shot = {k: (w @ v)[go] for k, v in dict(reward=r, miss=miss, clean=clean, drop=drop).items()}
        shot["when"] = self.k[go] * STEP
        shot["high"] = path[2][0][go, 2]
        self.held &= ~go
        self.k += 1
        self.free += (~self.held).float()
        v = B.qvel[:, self.va]
        q = B.qpos[:, self.qa]
        w_, x, y, z = B.qpos[:, 3:7].unbind(1)
        up = 1 - 2 * (x * x + y * y)
        bad = ~torch.isfinite(B.qpos).all(1) | ~torch.isfinite(B.qvel).all(1)
        fell = (B.qpos[:, 2] < 0.45) | (up < 0.6) | bad
        to = self.hoop - B.qpos[:, :2]
        face = ((1 - 2 * (y * y + z * z)) * to[:, 0] + 2 * (x * y + w_ * z) * to[:, 1]) / to.norm(
            dim=1
        ).clamp(min=0.1)  # 1 = facing the hoop, -1 = back turned
        if REF is not None:
            fell = fell | (face < 0.5)  # turning more than 60 degrees away counts as a fall
        pen = (
            0.0006 * (a - self.act).pow(2).sum(1)
            + 3e-6 * self.force[:, :29].pow(2).sum(1)
            + 0.02 * (v.abs() - 0.8 * self.vmax).clamp(min=0).pow(2).sum(1).clamp(max=50)
        )
        touch = self.touches()
        pen = pen + 0.06 * touch.clamp(max=3)  # don't lean the ball or the arms on the body
        ref = self.ref[self.k.long().clamp(max=STEPS)]
        far = ((q - ref).pow(2) * self.care).sum(1)  # distance from the form
        calm = (self.free > 20).float() * (
            0.03 * (q - ref)[:, :15].pow(2).sum(1) + 0.02 * B.qvel[:, :2].pow(2).sum(1)
        )
        rew = (
            0.06
            + 0.04 * up
            - pen
            - calm
            + (FORM * torch.exp(-far / 0.15) - 0.15 * (0.94 - face).clamp(min=0) if REF is not None else 0)
        )
        rew = rew.nan_to_num(0).clamp(-2, 1)
        rew[go] += 3 * shot["reward"].nan_to_num(-3)
        rew = rew - fell.float() * torch.where(self.held, 15.0, 6.0)
        done = fell | (self.k >= STEPS)
        self.act = a.clamp(-10, 10).clone()
        info = dict(
            shot,
            touch=(touch > 0).float(),
            form=far.sqrt(),
            turn=torch.rad2deg(torch.acos(face.clamp(-1, 1))),
            fell=fell[done].float(),
            length=self.k[done] * STEP,
        )
        self.reset(done)
        return rew, done, info


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        mlp = lambda k: nn.Sequential(
            nn.Linear(NOBS, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, k),
        )
        self.pi, self.vf = mlp(NACT), mlp(1)
        self.logstd = nn.Parameter(torch.full((NACT,), -0.7))
        self.logstd.data[29] = 0.0
        self.register_buffer("mean", torch.zeros(NOBS))
        self.register_buffer("var", torch.ones(NOBS))
        self.register_buffer("count", torch.tensor(1e-4))
        with torch.no_grad():
            self.pi[-1].weight *= 0.01
            self.pi[-1].bias *= 0

    def norm(self, o):
        return ((o - self.mean) / (self.var + 1e-4).sqrt()).clamp(-6, 6)

    def see(self, o):
        m, v, n = o.mean(0), o.var(0), len(o)
        d = m - self.mean
        t = self.count + n
        self.var = (self.var * self.count + v * n + d * d * self.count * n / t) / t
        self.mean = self.mean + d * n / t
        self.count = t.clamp(max=5e7)


def train(run, secs, n=4096, start=None, H=24, epochs=4, batches=6, detailed=False, polish=None):
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    run.mkdir(parents=True, exist_ok=True)
    if detailed:
        dev = "cpu"
        torch.set_num_threads(3)
    if start and REF is None and "form" in (d := torch.load(start, map_location="cpu")):
        use_form(*d["form"])
    env = Env(n, dev, detailed)
    P = Policy().to(dev)
    P.load_state_dict(torch.load(start, map_location=dev)["model"]) if start else None
    noise = float(os.environ.get("NOISE", 0))  # optional: start again with this much random wobble
    if noise:
        P.logstd.data[:] = np.log(noise)
    elif REF is not None:
        P.logstd.data[:29] = P.logstd.data[:29].clamp(min=-1.0)
        P.logstd.data[29] = 0.0
    warm = int(
        os.environ.get("WARM", 0)
    )  # optional: first updates that only retrain the value network, after a reward change
    if polish:
        P.logstd.data[:] = np.log(polish)  # final stage: little random wobble, small steps
    low, bonus = (5e-6, 0.0) if polish else (5e-5, 0.0005 if noise else 0.006 if REF is not None else 0.002)
    low = 3e-5 if warm else low
    lr = 2e-5 if polish else 1e-4 if start else 5e-4
    opt = torch.optim.Adam(P.parameters(), lr=lr)
    log = open(run / "log.jsonl", "w")
    o = env.obs()
    t0 = time.time()
    it = 0
    saved = 0
    steps = 0
    save = lambda name: torch.save(
        dict(
            model=P.state_dict(),
            steps=steps,
            **(dict(form=(REF.tolist(), FIRST, LAST)) if REF is not None else {}),
        ),
        run / name,
    )
    save("0000.pt")
    with torch.no_grad():  # stagger the robots, so every update sees every part of the throw
        turn = torch.arange(n, device=dev) % STEPS
        for k in range(STEPS):
            env.step(P.pi(P.norm(env.obs().nan_to_num(0))))
            env.reset(turn == k)
        o = env.obs().nan_to_num(0)
    while time.time() - t0 < secs:
        O, A, L, V, R, D = [], [], [], [], [], []
        I = {}
        with torch.no_grad():
            for _ in range(H):
                P.see(o)
                x = P.norm(o)
                mu = P.pi(x)
                sd = P.logstd.exp()
                a = mu + sd * torch.randn_like(mu)
                O.append(x)
                A.append(a)
                V.append(P.vf(x)[:, 0])
                L.append((-(((a - mu) / sd) ** 2) / 2 - P.logstd).sum(1))
                r, d, info = env.step(a)
                R.append(r)
                D.append(d.float())
                o = env.obs().nan_to_num(0)
                for k, v in info.items():
                    I.setdefault(k, []).append(v)
            nxt = P.vf(P.norm(o))[:, 0]
            adv = torch.zeros_like(nxt)
            G_ = [None] * H
            for h in reversed(range(H)):
                delta = R[h] + 0.99 * nxt * (1 - D[h]) - V[h]
                adv = delta + 0.99 * 0.95 * (1 - D[h]) * adv
                G_[h] = adv
                nxt = V[h]
            O, A, L, V, AD = (torch.cat(z) for z in (O, A, L, V, G_))
            RET = AD + V
            AD = (AD - AD.mean()) / (AD.std() + 1e-6)
        if warm:
            lr = 3e-4 if it < warm else 1e-5 if it == warm else lr
        for g in opt.param_groups:
            g["lr"] = lr
        for _ in range(epochs):
            for i in torch.randperm(len(O), device=dev).chunk(batches):
                mu = P.pi(O[i])
                lp = (-(((A[i] - mu) / P.logstd.exp()) ** 2) / 2 - P.logstd).sum(1)
                lr_ = lp - L[i]
                ratio = lr_.exp()
                v = P.vf(O[i])[:, 0]
                vl = torch.max((v - RET[i]) ** 2, (V[i] + (v - V[i]).clamp(-1, 1) - RET[i]) ** 2).mean()
                loss = (
                    -torch.min(ratio * AD[i], ratio.clamp(0.8, 1.2) * AD[i]).mean()
                    + 0.5 * vl
                    - bonus * P.logstd.sum()
                )
                if it < warm:
                    loss = 0.5 * vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(P.parameters(), 1.0)
                opt.step()
                kl = (ratio - 1 - lr_).mean().item()
                if it >= warm:
                    lr = max(lr / 1.5, low) if kl > 0.025 else min(lr * 1.5, 1e-3) if kl < 0.008 else lr
                for g in opt.param_groups:
                    g["lr"] = lr
            P.logstd.data.clamp_(-3, 0.3)
        it += 1
        steps += n * H
        m = lambda k, f=torch.mean: (
            float(f(torch.cat(I[k]))) if k in I and sum(map(len, I[k])) else float("nan")
        )
        row = dict(
            it=it,
            steps=steps,
            secs=time.time() - t0,
            reward=torch.stack(R).mean().item(),
            miss=m("miss", torch.median),
            clean=m("clean"),
            drop=m("drop", torch.median),
            when=m("when"),
            fell=m("fell"),
            touch=m("touch"),
            form=m("form"),
            turn=m("turn"),
            high=m("high"),
            length=m("length"),
            std=P.logstd.exp().mean().item(),
            lr=lr,
        )
        log.write(json.dumps(row) + "\n")
        log.flush()
        if it % 25 == 1:
            print(" ".join(f"{k}={v:.3g}" for k, v in row.items()), flush=True)
        if time.time() - t0 > (saved + 1) * secs / 12:
            saved += 1
            save(f"{saved:04d}.pt")
    if detailed:
        env.b.close()
    save("last.pt")
    print("steps/s", int(steps / (time.time() - t0)), flush=True)


class Player:
    """Plays a policy in ordinary MuJoCo: real hoop and backboard, motor speed limits, 2 ms physics."""

    def __init__(self, path):
        self.P = Policy()
        d = torch.load(path, map_location="cpu")
        self.P.load_state_dict(d["model"])
        self.steps = d["steps"]
        "form" in d and use_form(*d["form"])
        torch.set_num_threads(1)
        self.S = throw.Sim(BALL, 3.0, HEIGHT)
        self.mass = self.S.m.body_mass[self.S.ball]
        self.inertia = self.S.m.body_inertia[self.S.ball].copy()

    def run(self, dist, side, seed=None, frame=None, secs=3.6):
        S = self.S
        m = S.m
        hoop = S.place(dist, side)
        s = mujoco.MjData(m)
        r = np.random.default_rng(seed)
        noisy = seed is not None
        f = r.uniform(0.97, 1.03) if noisy else 1.0
        gain = r.uniform(0.97, 1.03) if noisy else 1.0
        off = r.normal(0, 0.01, 29) if noisy else 0
        late = r.normal(0, 0.004) if noisy else 0
        m.body_mass[S.ball] = self.mass * f
        m.body_inertia[S.ball] = self.inertia * f
        s.qpos[2], s.qpos[3] = 0.78, 1
        s.qpos[S.qa] = Q0
        mujoco.mj_forward(m, s)
        s.qpos[S.bq : S.bq + 3] = s.xpos[S.hand] + s.xmat[S.hand].reshape(3, 3) @ m.eq_data[0][3:6]
        s.qpos[S.bq + 3 : S.bq + 7] = s.xquat[S.hand]
        t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        act = torch.zeros(1, NACT)
        held = True
        rel = 1e9
        scored = False
        low = 1.0
        up_end = 1.0
        for k in range(int(secs / 0.002)):
            if k % 10 == 0:
                i = k // 10
                idle = i >= STEPS
                if not idle:
                    with torch.no_grad():
                        o, _ = observe(
                            t(s.qpos)[None],
                            t(s.qvel)[None],
                            S.bq,
                            S.bv,
                            torch.tensor(S.qa),
                            torch.tensor(S.va),
                            act,
                            torch.tensor([float(i)]),
                            torch.tensor([held]),
                            t(hoop)[None],
                            t(Q0),
                        )
                        a = self.P.pi(self.P.norm(o))
                        act = a.clamp(-10, 10)
                    tgt = (
                        np.clip(
                            (REF[min(i + 1, STEPS)] if REF is not None else Q0) + SCALE * a[0, :29].numpy(),
                            *S.rng.T,
                        )
                        + off
                    )
                    if held and rel > 1e8 and ((a[0, 29] > 1.5 and i >= FIRST) or i >= LAST):
                        rel = k * 0.002 + 0.008 + late
                else:
                    s.qvel[:6] *= 0
                    s.qvel[S.va] *= 0  # attempt over: hold still while the ball lands
            v = s.qvel[S.va]
            tau = np.clip(KP * gain * (tgt - s.qpos[S.qa]) - KD * v, -S.lim, S.lim)
            s.ctrl[:29] = np.where((np.abs(v) > VMAX) & (tau * v > 0), 0, tau)
            if held and k * 0.002 >= rel:
                s.eq_active[0] = 0
                held = False
                out = (s.qpos[S.bq : S.bq + 3].copy(), s.qvel[S.bv : S.bv + 3].copy(), k * 0.002)
            z0 = s.qpos[S.bq + 2]
            mujoco.mj_step(m, s)
            if (
                not held
                and z0 >= HEIGHT > s.qpos[S.bq + 2]
                and np.hypot(*(s.qpos[S.bq : S.bq + 2] - hoop)) < RIM - 0.02
            ):
                scored = True
            if k * 0.002 < STEPS * STEP:
                low = min(low, s.qpos[2])
                q = s.qpos[3:7]
                up_end = min(up_end, 1 - 2 * (q[1] ** 2 + q[2] ** 2))
            if frame and k % 10 == 0:
                frame(s, k * 0.002)
        x, v, w = out
        _, miss, _, drop = flight(t(x), t(v), t(hoop))
        return dict(
            scored=scored,
            stood=bool(low > 0.45 and up_end > 0.6),
            miss=float(miss),
            drop=float(drop),
            speed=float(np.linalg.norm(v)),
            when=w,
            height=float(x[2]),
        )


def test_one(a):
    global PL
    PL = globals().get("PL") or Player(a[0])
    return PL.run(*a[1:])


def test(path, n=120, spots=12345):
    import multiprocessing as mp

    r = np.random.default_rng(spots)
    c = [(r.uniform(NEAR, FAR), r.uniform(-SIDE, SIDE)) for _ in range(n)]
    with mp.get_context("spawn").Pool(6) as pool:
        for label, seed in (("no errors   ", lambda i: None), ("small errors", lambda i: i)):
            o = pool.map(test_one, [(path, *c[i], seed(i)) for i in range(n)], chunksize=5)
            g = lambda k: np.median([x[k] for x in o])
            print(
                f"{label}: scored {np.mean([x['scored'] for x in o]):.0%}, stayed up {np.mean([x['stood'] for x in o]):.0%}, median miss {g('miss'):.2f} m, speed {g('speed'):.1f} m/s, drop {g('drop'):.0f} deg, let go at {g('when'):.2f} s from {g('height'):.2f} m",
                flush=True,
            )


def film(path, video, spots=((2.3, -10), (2.8, 8), (3.3, -5), (3.8, 12)), w=480, h=440):
    import subprocess

    P = Player(path)
    r = mujoco.Renderer(P.S.m, h, w)
    C = []
    for look, dist, el, az in (
        ([2.05, 0, 1.95], 7.0, -5, 105),
        ([1.5, 0, 1.95], 5.6, -7, 0),
        ([0.1, 0, 0.95], 2.6, -8, 125),
    ):
        c = mujoco.MjvCamera()
        c.lookat[:] = look
        c.distance, c.elevation, c.azimuth = dist, el, az
        C.append(c)
    f = subprocess.Popen(
        f"ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s {3 * w}x{h} -r 50 -i - -pix_fmt yuv420p {video}".split(),
        stdin=subprocess.PIPE,
    )

    def fr(s, t):
        v = []
        for c in C:
            r.update_scene(s, c)
            v.append(r.render().copy())
        f.stdin.write(np.concatenate(v, 1).tobytes())

    for d, a in spots:
        print(d, a, P.run(d, np.radians(a), None, fr, 3.0))
    f.stdin.close()
    f.wait()


if __name__ == "__main__":
    a = sys.argv
    if os.environ.get("FORM_FILE"):
        use_form(**np.load(os.environ["FORM_FILE"]))
    if a[1] == "train":
        train(Path(a[2]), float(a[3]), int(a[4]) if len(a) > 4 else 4096, a[5] if len(a) > 5 else None)
    elif a[1] == "polish":
        train(Path(a[2]), float(a[3]), int(a[4]), a[5], polish=0.08)
    elif a[1] == "tune":
        train(Path(a[2]), float(a[3]), int(a[4]), a[5], detailed=True)
    elif a[1] == "test":
        test(a[2], *map(int, a[3:5]))
    else:
        film(a[2], a[3])
