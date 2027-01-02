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
# how far (rad) an output of 1 moves each joint's target
SCALE = np.array([0.35] * 12 + [0.25] * 3 + [0.6] * 14)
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
    rotation = torch.stack(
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
    in_body = lambda v: torch.einsum("nji,nj->ni", rotation, v)
    top = torch.stack([hoop[:, 0] - qpos[:, 0], hoop[:, 1] - qpos[:, 1], HEIGHT - qpos[:, 2]], 1)
    return torch.cat(
        [
            rotation[:, 2],
            in_body(qvel[:, :3]),
            qvel[:, 3:6] * 0.25,
            qpos[:, 2:3],
            qpos[:, qa] - q0,
            qvel[:, va] * 0.05,
            act,
            (k / 50.0)[:, None],
            held.float()[:, None],
            in_body(top) * 0.5,
            in_body(qpos[:, bq : bq + 3] - qpos[:, :3]) * held[:, None],
        ],
        1,
    ), rotation[:, 2, 2]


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
        self.b = sim = batch.Detailed(n) if detailed else batch.Batch(n, dev)
        model = sim.mj
        self.n, self.dev = n, dev
        floats = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
        joints = model.actuator_trnid[:29, 0]
        ints = lambda a: torch.tensor(np.asarray(a), dtype=torch.long, device=dev)
        self.qa, self.va = ints(model.jnt_qposadr[joints]), ints(model.jnt_dofadr[joints])
        self.ball = model.body("ball").id
        ball_joint = model.body_jntadr[self.ball]
        self.bq, self.bv = int(model.jnt_qposadr[ball_joint]), int(model.jnt_dofadr[ball_joint])
        self.lo, self.hi = floats(model.jnt_range[joints, 0]), floats(model.jnt_range[joints, 1])
        self.q0, self.scale, self.vmax = floats(Q0), floats(SCALE), floats(VMAX)
        self.ref = floats(REF if REF is not None else np.tile(Q0, (STEPS + 1, 1)))
        self.care = floats(CARE)
        self.s0 = floats(sim.d0.qpos)
        if detailed:
            self.eq, self.warm, self.force = sim.eq, torch.zeros(n, 1), sim.force
        else:
            view = lambda k: wp.to_torch(getattr(sim.d, k))
            self.eq, self.warm, self.force = view("eq_active"), view("qacc_warmstart"), view("actuator_force")
            with wp.ScopedDevice(dev):  # a different ball weight for each robot
                for k in ("body_mass", "body_inertia"):
                    array = getattr(sim.m, k)
                    tensor = wp.to_torch(array)[:1]
                    each = tensor.repeat(n, *[1] * (tensor.ndim - 1)).contiguous()
                    setattr(sim.m, k, wp.clone(wp.from_torch(each, dtype=array.dtype)))
                self.mass, self.inertia = wp.to_torch(sim.m.body_mass), wp.to_torch(sim.m.body_inertia)
                self.mass0, self.inertia0 = (
                    self.mass[0, self.ball].clone(),
                    self.inertia[0, self.ball].clone(),
                )
                with wp.ScopedCapture() as capture:
                    mjw.step(sim.m, sim.d)
                sim.graph = getattr(capture, "graph", None)
        name = [model.body(b).name for b in model.geom_bodyid]
        robot = model.body_rootid[model.geom_bodyid] == model.body("pelvis").id
        mover = np.array([x == "ball" or any(k in x for k in ("elbow", "wrist", "hand")) for x in name])
        self.mover, self.rest = (torch.tensor(x, device=dev) for x in (mover, robot & ~mover))
        zeros = lambda *s: torch.zeros(n, *s, device=dev)
        self.k, self.act, self.held, self.hoop, self.gain, self.off, self.free = (
            zeros(),
            zeros(NACT),
            zeros().bool(),
            zeros(2),
            zeros(1),
            zeros(29),
            zeros(),
        )
        self.reset(torch.ones(n, dtype=torch.bool, device=dev))

    def reset(self, who):
        count = int(who.sum())
        if not count:
            return
        random = lambda *s: torch.rand(count, *s, device=self.dev)
        sim = self.b
        qpos = self.s0.repeat(count, 1)
        qpos[:, self.qa[:12]] += 0.04 * (random(12) - 0.5)
        sim.qpos[who] = qpos
        sim.qvel[who] = 0
        self.warm[who] = 0
        self.eq[who] = True
        distance, angle = NEAR + (FAR - NEAR) * random(), SIDE * (2 * random() - 1)
        self.hoop[who] = torch.stack([distance * torch.cos(angle), distance * torch.sin(angle)], 1)
        self.k[who] = 0
        self.act[who] = 0
        self.held[who] = True
        self.free[who] = 0
        self.gain[who] = 0.97 + 0.06 * random(1)
        self.off[who] = 0.01 * torch.randn(count, 29, device=self.dev)
        mass_factor = 0.97 + 0.06 * random()
        if self.detailed:
            sim.mass[who] = mass_factor[:, None]
        else:
            self.mass[who, self.ball] = self.mass0 * mass_factor
            self.inertia[who, self.ball] = self.inertia0 * mass_factor[:, None]

    def touches(self):
        """How many places the ball or an arm is touching the rest of the body, for each robot."""
        if self.detailed:
            return self.b.touch[:, 0]
        import warp as wp

        contact = self.b.d.contact
        geoms, dist, world = (
            wp.to_torch(contact.geom).long(),
            wp.to_torch(contact.dist),
            wp.to_torch(contact.worldid).long(),
        )
        one, other = geoms[:, 0].clamp(min=0), geoms[:, 1].clamp(min=0)
        live = torch.arange(len(dist), device=self.dev) < wp.to_torch(self.b.d.nacon)[0]
        hit = (
            live & (dist < 0) & ((self.mover[one] & self.rest[other]) | (self.mover[other] & self.rest[one]))
        )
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

    def step(self, action):
        sim = self.b
        go = self.held & (((action[:, 29] > 1.5) & (self.k >= FIRST)) | (self.k >= LAST))
        q = sim.qpos[:, self.qa]
        target = (
            torch.minimum(
                torch.maximum(
                    self.ref[(self.k + 1).long().clamp(max=STEPS)] + self.scale * action[:, :29], self.lo
                ),
                self.hi,
            )
            + self.off
        )
        ball = lambda: (
            sim.qpos[:, self.bq : self.bq + 3].clone(),
            sim.qvel[:, self.bv : self.bv + 3].clone(),
        )
        path = [ball()]
        penalty = 0
        for i in range(5):
            for _ in range(self.fine):
                q = sim.qpos[:, self.qa]
                sim.ctrl[:, :29] = q + self.gain * (target - q)
                sim.physics()
            if i < 4:
                path.append(ball())
            if i == 3:
                # shots count as let go 8 ms after the decision, as in Player; held 8 ms longer here so both
                # sides are known
                self.eq[go] = False
        reward, miss, clean, drop = flight(
            torch.stack([p for p, _ in path]), torch.stack([v for _, v in path]), self.hoop
        )
        if REF is not None:  # a form should also let go high, above the head, on shots that land close
            high = ((torch.stack([p[:, 2] for p, _ in path]) - 1.15) / 0.35).clamp(0, 1)
            reward = reward + 1.25 * high * (
                torch.exp(-((miss / 0.6) ** 2)) + torch.exp(-((miss / 0.15) ** 2))
            )
        weights = torch.exp(-(torch.tensor([2.0, 1.0, 0.0, 1.0, 2.0], device=self.dev) ** 2) / 2)
        weights = weights / weights.sum()
        shot = {
            k: (weights @ v)[go] for k, v in dict(reward=reward, miss=miss, clean=clean, drop=drop).items()
        }
        shot["when"] = self.k[go] * STEP
        shot["high"] = path[2][0][go, 2]
        self.held &= ~go
        self.k += 1
        self.free += (~self.held).float()
        v = sim.qvel[:, self.va]
        q = sim.qpos[:, self.qa]
        w_, x, y, z = sim.qpos[:, 3:7].unbind(1)
        up = 1 - 2 * (x * x + y * y)
        bad = ~torch.isfinite(sim.qpos).all(1) | ~torch.isfinite(sim.qvel).all(1)
        fell = (sim.qpos[:, 2] < 0.45) | (up < 0.6) | bad
        to = self.hoop - sim.qpos[:, :2]
        # 1 = facing the hoop, -1 = back turned
        face = ((1 - 2 * (y * y + z * z)) * to[:, 0] + 2 * (x * y + w_ * z) * to[:, 1]) / to.norm(
            dim=1
        ).clamp(min=0.1)
        if REF is not None:
            fell = fell | (face < 0.5)  # turning more than 60 degrees away counts as a fall
        penalty = (
            0.0006 * (action - self.act).pow(2).sum(1)
            + 3e-6 * self.force[:, :29].pow(2).sum(1)
            + 0.02 * (v.abs() - 0.8 * self.vmax).clamp(min=0).pow(2).sum(1).clamp(max=50)
        )
        touch = self.touches()
        penalty = penalty + 0.06 * touch.clamp(max=3)  # don't lean the ball or the arms on the body
        ref = self.ref[self.k.long().clamp(max=STEPS)]
        far = ((q - ref).pow(2) * self.care).sum(1)  # distance from the form
        calm = (self.free > 20).float() * (
            0.03 * (q - ref)[:, :15].pow(2).sum(1) + 0.02 * sim.qvel[:, :2].pow(2).sum(1)
        )
        points = (
            0.06
            + 0.04 * up
            - penalty
            - calm
            + (FORM * torch.exp(-far / 0.15) - 0.15 * (0.94 - face).clamp(min=0) if REF is not None else 0)
        )
        points = points.nan_to_num(0).clamp(-2, 1)
        points[go] += 3 * shot["reward"].nan_to_num(-3)
        points = points - fell.float() * torch.where(self.held, 15.0, 6.0)
        done = fell | (self.k >= STEPS)
        self.act = action.clamp(-10, 10).clone()
        info = dict(
            shot,
            touch=(touch > 0).float(),
            form=far.sqrt(),
            turn=torch.rad2deg(torch.acos(face.clamp(-1, 1))),
            fell=fell[done].float(),
            length=self.k[done] * STEP,
        )
        self.reset(done)
        return points, done, info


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

    def see(self, obs):
        mean, var, count = obs.mean(0), obs.var(0), len(obs)
        shift = mean - self.mean
        total = self.count + count
        self.var = (self.var * self.count + var * count + shift * shift * self.count * count / total) / total
        self.mean = self.mean + shift * count / total
        self.count = total.clamp(max=5e7)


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
    policy = Policy().to(dev)
    if start:
        policy.load_state_dict(torch.load(start, map_location=dev)["model"])
    noise = float(os.environ.get("NOISE", 0))  # optional: start again with this much random wobble
    if noise:
        policy.logstd.data[:] = np.log(noise)
    elif REF is not None:
        policy.logstd.data[:29] = policy.logstd.data[:29].clamp(min=-1.0)
        policy.logstd.data[29] = 0.0
    # optional: first updates that only retrain the value network, after a reward change
    warm = int(os.environ.get("WARM", 0))
    if polish:
        policy.logstd.data[:] = np.log(polish)  # final stage: little random wobble, small steps
    low, bonus = (5e-6, 0.0) if polish else (5e-5, 0.0005 if noise else 0.006 if REF is not None else 0.002)
    low = 3e-5 if warm else low
    lr = 2e-5 if polish else 1e-4 if start else 5e-4
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    log = open(run / "log.jsonl", "w")
    obs = env.obs()
    t0 = time.time()
    it = 0
    saved = 0
    steps = 0
    save = lambda name: torch.save(
        dict(
            model=policy.state_dict(),
            steps=steps,
            **(dict(form=(REF.tolist(), FIRST, LAST)) if REF is not None else {}),
        ),
        run / name,
    )
    save("0000.pt")
    with torch.no_grad():  # stagger the robots, so every update sees every part of the throw
        turn = torch.arange(n, device=dev) % STEPS
        for k in range(STEPS):
            env.step(policy.pi(policy.norm(env.obs().nan_to_num(0))))
            env.reset(turn == k)
        obs = env.obs().nan_to_num(0)
    while time.time() - t0 < secs:
        seen, actions, log_probs, values, rewards, ends = [], [], [], [], [], []
        infos = {}
        with torch.no_grad():
            for _ in range(H):
                policy.see(obs)
                inputs = policy.norm(obs)
                mean = policy.pi(inputs)
                std = policy.logstd.exp()
                action = mean + std * torch.randn_like(mean)
                seen.append(inputs)
                actions.append(action)
                values.append(policy.vf(inputs)[:, 0])
                log_probs.append((-(((action - mean) / std) ** 2) / 2 - policy.logstd).sum(1))
                reward, done, info = env.step(action)
                rewards.append(reward)
                ends.append(done.float())
                obs = env.obs().nan_to_num(0)
                for k, v in info.items():
                    infos.setdefault(k, []).append(v)
            next_value = policy.vf(policy.norm(obs))[:, 0]
            running = torch.zeros_like(next_value)
            advantages = [None] * H
            for step in reversed(range(H)):
                delta = rewards[step] + 0.99 * next_value * (1 - ends[step]) - values[step]
                running = delta + 0.99 * 0.95 * (1 - ends[step]) * running
                advantages[step] = running
                next_value = values[step]
            seen, actions, log_probs, values, advantage = (
                torch.cat(z) for z in (seen, actions, log_probs, values, advantages)
            )
            returns = advantage + values
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
        if warm:
            lr = 3e-4 if it < warm else 1e-5 if it == warm else lr
        for g in opt.param_groups:
            g["lr"] = lr
        for _ in range(epochs):
            for i in torch.randperm(len(seen), device=dev).chunk(batches):
                mean = policy.pi(seen[i])
                log_prob = (-(((actions[i] - mean) / policy.logstd.exp()) ** 2) / 2 - policy.logstd).sum(1)
                log_ratio = log_prob - log_probs[i]
                ratio = log_ratio.exp()
                v = policy.vf(seen[i])[:, 0]
                value_loss = torch.max(
                    (v - returns[i]) ** 2, (values[i] + (v - values[i]).clamp(-1, 1) - returns[i]) ** 2
                ).mean()
                loss = (
                    -torch.min(ratio * advantage[i], ratio.clamp(0.8, 1.2) * advantage[i]).mean()
                    + 0.5 * value_loss
                    - bonus * policy.logstd.sum()
                )
                if it < warm:
                    loss = 0.5 * value_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                kl = (ratio - 1 - log_ratio).mean().item()
                if it >= warm:
                    lr = max(lr / 1.5, low) if kl > 0.025 else min(lr * 1.5, 1e-3) if kl < 0.008 else lr
                for g in opt.param_groups:
                    g["lr"] = lr
            policy.logstd.data.clamp_(-3, 0.3)
        it += 1
        steps += n * H
        average = lambda k, f=torch.mean: (
            float(f(torch.cat(infos[k]))) if k in infos and sum(map(len, infos[k])) else float("nan")
        )
        row = dict(
            it=it,
            steps=steps,
            secs=time.time() - t0,
            reward=torch.stack(rewards).mean().item(),
            miss=average("miss", torch.median),
            clean=average("clean"),
            drop=average("drop", torch.median),
            when=average("when"),
            fell=average("fell"),
            touch=average("touch"),
            form=average("form"),
            turn=average("turn"),
            high=average("high"),
            length=average("length"),
            std=policy.logstd.exp().mean().item(),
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
        saved = torch.load(path, map_location="cpu")
        self.P.load_state_dict(saved["model"])
        self.steps = saved["steps"]
        if "form" in saved:
            use_form(*saved["form"])
        torch.set_num_threads(1)
        self.S = throw.Sim(BALL, 3.0, HEIGHT)
        self.mass = self.S.m.body_mass[self.S.ball]
        self.inertia = self.S.m.body_inertia[self.S.ball].copy()

    def run(self, dist, side, seed=None, frame=None, secs=3.6):
        sim = self.S
        model = sim.m
        hoop = sim.place(dist, side)
        data = mujoco.MjData(model)
        rng = np.random.default_rng(seed)
        noisy = seed is not None
        mass_factor = rng.uniform(0.97, 1.03) if noisy else 1.0
        gain = rng.uniform(0.97, 1.03) if noisy else 1.0
        joint_error = rng.normal(0, 0.01, 29) if noisy else 0
        late = rng.normal(0, 0.004) if noisy else 0
        model.body_mass[sim.ball] = self.mass * mass_factor
        model.body_inertia[sim.ball] = self.inertia * mass_factor
        data.qpos[2], data.qpos[3] = 0.78, 1
        data.qpos[sim.qa] = Q0
        mujoco.mj_forward(model, data)
        data.qpos[sim.bq : sim.bq + 3] = (
            data.xpos[sim.hand] + data.xmat[sim.hand].reshape(3, 3) @ model.eq_data[0][3:6]
        )
        data.qpos[sim.bq + 3 : sim.bq + 7] = data.xquat[sim.hand]
        floats = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        act = torch.zeros(1, NACT)
        held = True
        release = 1e9
        scored = False
        low = 1.0
        up_end = 1.0
        for step in range(int(secs / 0.002)):
            if step % 10 == 0:
                decision = step // 10
                idle = decision >= STEPS
                if not idle:
                    with torch.no_grad():
                        obs, _ = observe(
                            floats(data.qpos)[None],
                            floats(data.qvel)[None],
                            sim.bq,
                            sim.bv,
                            torch.tensor(sim.qa),
                            torch.tensor(sim.va),
                            act,
                            torch.tensor([float(decision)]),
                            torch.tensor([held]),
                            floats(hoop)[None],
                            floats(Q0),
                        )
                        action = self.P.pi(self.P.norm(obs))
                        act = action.clamp(-10, 10)
                    target = (
                        np.clip(
                            (REF[min(decision + 1, STEPS)] if REF is not None else Q0)
                            + SCALE * action[0, :29].numpy(),
                            *sim.rng.T,
                        )
                        + joint_error
                    )
                    if (
                        held
                        and release > 1e8
                        and ((action[0, 29] > 1.5 and decision >= FIRST) or decision >= LAST)
                    ):
                        release = step * 0.002 + 0.008 + late
                else:
                    data.qvel[:6] *= 0
                    data.qvel[sim.va] *= 0  # attempt over: hold still while the ball lands
            v = data.qvel[sim.va]
            tau = np.clip(KP * gain * (target - data.qpos[sim.qa]) - KD * v, -sim.lim, sim.lim)
            data.ctrl[:29] = np.where((np.abs(v) > VMAX) & (tau * v > 0), 0, tau)
            if held and step * 0.002 >= release:
                data.eq_active[0] = 0
                held = False
                out = (
                    data.qpos[sim.bq : sim.bq + 3].copy(),
                    data.qvel[sim.bv : sim.bv + 3].copy(),
                    step * 0.002,
                )
            height_before = data.qpos[sim.bq + 2]
            mujoco.mj_step(model, data)
            if (
                not held
                and height_before >= HEIGHT > data.qpos[sim.bq + 2]
                and np.hypot(*(data.qpos[sim.bq : sim.bq + 2] - hoop)) < RIM - 0.02
            ):
                scored = True
            if step * 0.002 < STEPS * STEP:
                low = min(low, data.qpos[2])
                q = data.qpos[3:7]
                up_end = min(up_end, 1 - 2 * (q[1] ** 2 + q[2] ** 2))
            if frame and step % 10 == 0:
                frame(data, step * 0.002)
        x, v, w = out
        _, miss, _, drop = flight(floats(x), floats(v), floats(hoop))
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

    rng = np.random.default_rng(spots)
    places = [(rng.uniform(NEAR, FAR), rng.uniform(-SIDE, SIDE)) for _ in range(n)]
    with mp.get_context("spawn").Pool(6) as pool:
        for label, seed in (("no errors   ", lambda i: None), ("small errors", lambda i: i)):
            results = pool.map(test_one, [(path, *places[i], seed(i)) for i in range(n)], chunksize=5)
            median = lambda k: np.median([x[k] for x in results])
            share = lambda k: np.mean([x[k] for x in results])
            print(
                f"{label}: scored {share('scored'):.0%}, stayed up {share('stood'):.0%}, "
                f"median miss {median('miss'):.2f} m, speed {median('speed'):.1f} m/s, drop {median('drop'):.0f} deg, "
                f"let go at {median('when'):.2f} s from {median('height'):.2f} m",
                flush=True,
            )


def film(path, video, spots=((2.3, -10), (2.8, 8), (3.3, -5), (3.8, 12)), w=480, h=440):
    import subprocess

    player = Player(path)
    renderer = mujoco.Renderer(player.S.m, h, w)
    cameras = []
    for look, dist, el, az in (
        ([2.05, 0, 1.95], 7.0, -5, 105),
        ([1.5, 0, 1.95], 5.6, -7, 0),
        ([0.1, 0, 0.95], 2.6, -8, 125),
    ):
        camera = mujoco.MjvCamera()
        camera.lookat[:] = look
        camera.distance, camera.elevation, camera.azimuth = dist, el, az
        cameras.append(camera)
    command = f"ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s {3 * w}x{h} -r 50 -i - -pix_fmt yuv420p"
    ffmpeg = subprocess.Popen([*command.split(), *video.split()], stdin=subprocess.PIPE)

    def add_frame(data, t):
        views = []
        for camera in cameras:
            renderer.update_scene(data, camera)
            views.append(renderer.render().copy())
        ffmpeg.stdin.write(np.concatenate(views, 1).tobytes())

    for distance, angle in spots:
        print(distance, angle, player.run(distance, np.radians(angle), None, add_frame, 3.0))
    ffmpeg.stdin.close()
    ffmpeg.wait()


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
