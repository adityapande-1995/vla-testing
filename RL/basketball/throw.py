"""How hard can a Unitree G1 throw a ball, and can it hit a hoop? Searches over one-arm throws (no learning yet).

  uv run throw.py max   BALL OUT.json                          hardest up-and-forward throw that keeps it standing
  uv run throw.py shot  BALL OUT.json DIST HEIGHT              search for a throw that scores
  uv run throw.py film  BALL SHOT.json DIST HEIGHT VIDEO.mp4   replay a saved throw and record it
  uv run throw.py check BALL SHOT.json DIST HEIGHT             repeat it 100 times with small errors added

BALL: mini, kids or full. DIST and HEIGHT: to the centre of the hoop, in metres.
Legs and waist: GR00T balance controller. Right arm: swings from a wind-up pose to an end pose.
Simplification: the ball is fixed to the hand until release, so gripping isn't simulated.
"""

import json, multiprocessing as mp, os, subprocess, sys, time
from collections import deque
import mujoco, numpy as np, onnxruntime as ort
from huggingface_hub import hf_hub_download, snapshot_download

BALLS = {
    "mini": (0.089, 0.30),
    "kids": (0.110, 0.48),
    "full": (0.120, 0.62),
}  # radius m, mass kg (sizes 3, 5, 7)
RIM = 0.2286
DT = 0.002
G = 9.81
LEG = [150, 150, 150, 300, 40, 40]
ARM = [50, 50, 80, 80, 40, 40, 40]
KP = np.array(LEG * 2 + [250] * 3 + ARM * 2, float)
KD = np.array([2, 2, 2, 4, 2, 2] * 2 + [5] * 3 + [3, 3, 3, 3, 1.5, 1.5, 1.5] * 2)
VMAX = np.array(
    [32, 20, 32, 20, 37, 37] * 2 + [32, 37, 37] + [37, 37, 37, 37, 37, 22, 22] * 2, float
)  # rad/s, from the G1 URDF
Q0 = np.zeros(29)
Q0[[0, 6]] = -0.1
Q0[[3, 9]] = 0.3
Q0[[4, 10]] = -0.2
R = slice(22, 29)
SETTLE = 0.9
# 7 wind-up angles, 7 end angles (shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw), swing time, release time
MEAN = np.array([-2.6, -0.2, 0, -0.4, 0, 0, 0, -1.5, -0.2, 0, 1.3, 0, 0, 0, 0.20, 0.22])
STD = np.array([0.6, 0.3, 0.6, 0.6, 0.7, 0.6, 0.6] * 2 + [0.08, 0.08])


def build(ball, dist=2.0, height=1.8, tune=None):
    r, mass = BALLS[ball]
    root = snapshot_download(
        "lerobot/unitree-g1-mujoco",
        revision="b00f8b114c3d5d98b44b7ad0285d631af73f4bc5",
        allow_patterns=["assets/scene_29dof.xml", "assets/g1_29dof_no_hand.xml", "assets/meshes/*"],
    )
    s = mujoco.MjSpec.from_file(root + "/assets/scene_29dof.xml")
    w = s.worldbody
    GT = mujoco.mjtGeom
    for x in list(s.sites):
        if x.name.endswith("marker"):
            x.rgba = [0, 0, 0, 0]
    b = w.add_body(name="ball", pos=[0.5, 0, 1])
    b.add_freejoint()
    b.add_geom(
        name="ball",
        type=GT.mjGEOM_SPHERE,
        size=[r, 0, 0],
        mass=mass,
        rgba=[0.95, 0.45, 0.1, 1],
        solref=[-6000, -12],
        condim=4,
    )
    orange = [0.95, 0.25, 0.1, 1]
    w = w.add_body(name="hoop", pos=[dist, 0, 0])  # its own body, so it can be moved
    for i in range(24):
        a, c = 2 * np.pi * i / 24, 2 * np.pi * (i + 1) / 24
        w.add_geom(
            type=GT.mjGEOM_CAPSULE,
            size=[0.009, 0, 0],
            rgba=orange,
            fromto=[RIM * np.cos(a), RIM * np.sin(a), height, RIM * np.cos(c), RIM * np.sin(c), height],
        )
    w.add_geom(
        type=GT.mjGEOM_BOX,
        size=[0.015, 0.55, 0.35],
        pos=[RIM + 0.12, 0, height + 0.28],
        rgba=[0.95, 0.95, 0.98, 0.75],
    )
    w.add_geom(type=GT.mjGEOM_BOX, size=[0.05, 0.03, 0.01], pos=[RIM + 0.055, 0, height], rgba=orange)
    w.add_geom(
        type=GT.mjGEOM_CYLINDER,
        size=[0.05, height / 2, 0],
        pos=[RIM + 0.3, 0, height / 2],
        rgba=[0.3, 0.3, 0.35, 1],
    )
    e = s.add_equality(
        type=mujoco.mjtEq.mjEQ_WELD,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        name1="right_rubber_hand",
        name2="ball",
        solref=[0.005, 1],
    )
    for n in ("right_rubber_hand", "right_wrist_yaw_link", "right_wrist_pitch_link"):
        s.add_exclude(bodyname1=n, bodyname2="ball")
    if tune:
        tune(s)
    m = s.compile()
    m.opt.timestep = DT
    m.vis.global_.offwidth, m.vis.global_.offheight = 960, 720
    m.eq_data[0, :11] = [
        0,
        0,
        0,
        0.11,
        0.02 + r,
        0.01,
        1,
        0,
        0,
        0,
        1,
    ]  # anchor, ball centre in the hand's frame, rotation, torque scale
    return m


class Sim:
    def __init__(self, *a):
        self.m = m = build(*a)
        o = ort.SessionOptions()
        o.intra_op_num_threads = o.inter_op_num_threads = 1
        self.net = ort.InferenceSession(
            hf_hub_download(
                "nepyope/GR00T-WholeBodyControl_g1",
                "GR00T-WholeBodyControl-Balance.onnx",
                revision="7bb8a672f5a4213c9261ea5ac1f3f034f5078638",
            ),
            o,
            providers=["CPUExecutionProvider"],
        )
        j = m.actuator_trnid[:29, 0]
        self.qa, self.va, self.rng = m.jnt_qposadr[j], m.jnt_dofadr[j], m.jnt_range[j]
        self.hand = m.body("right_rubber_hand").id
        self.ball = m.body("ball").id
        fj = m.body_jntadr[self.ball]
        self.bq, self.bv = m.jnt_qposadr[fj], m.jnt_dofadr[fj]
        self.lim = m.actuator_ctrlrange[:29, 1]

    def place(self, dist, side):
        """Move the hoop: distance in metres, angle to the side in radians. Returns its centre (x, y)."""
        h = self.m.body("hoop").id
        self.m.body_pos[h] = [dist * np.cos(side), dist * np.sin(side), 0]
        self.m.body_quat[h] = [np.cos(side / 2), 0, 0, np.sin(side / 2)]
        return self.m.body_pos[h][:2].copy()

    def run(self, p, after=1.0, frame=None, hoop=None):
        m = self.m
        s = mujoco.MjData(m)
        wind, end = np.clip(p[:7], *self.rng[R].T), np.clip(p[7:14], *self.rng[R].T)
        T, rel = np.clip(p[14], 0.06, 0.6), np.clip(p[15], 0.04, 0.6)
        s.qpos[2], s.qpos[3] = 0.78, 1
        s.qpos[self.qa] = Q0
        mujoco.mj_forward(m, s)
        s.qpos[self.bq : self.bq + 3] = (
            s.xpos[self.hand] + s.xmat[self.hand].reshape(3, 3) @ m.eq_data[0][3:6]
        )
        s.qpos[self.bq + 3 : self.bq + 7] = s.xquat[self.hand]
        hist = deque([np.zeros(86, np.float32)] * 6, maxlen=6)
        act = np.zeros(15, np.float32)
        tgt = Q0.copy()
        out = None
        scored = False
        peak = np.zeros(7)
        held = deque(maxlen=11)
        for k in range(int((SETTLE + rel + after) / DT)):
            t = k * DT
            if k % 10 == 0:
                w, x, y, z = s.qpos[3:7]
                g = [2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)]
                hist.append(
                    np.concatenate(
                        [
                            [0, 0, 0, 0.74, 0, 0, 0],
                            s.qvel[3:6] * 0.25,
                            g,
                            s.qpos[self.qa] - Q0,
                            s.qvel[self.va] * 0.05,
                            act,
                        ]
                    ).astype(np.float32)
                )
                act = self.net.run(None, {self.net.get_inputs()[0].name: np.concatenate(hist)[None]})[
                    0
                ].squeeze()
                tgt[:15] = Q0[:15] + act * 0.25
            a = min(1, t / 0.6)
            tgt[R] = (
                wind * (a * a * (3 - 2 * a)) if t < SETTLE else wind + (end - wind) * min(1, (t - SETTLE) / T)
            )
            v = s.qvel[self.va]
            tau = np.clip(KP * (tgt - s.qpos[self.qa]) - KD * v, -self.lim, self.lim)
            s.ctrl[:29] = np.where((np.abs(v) > VMAX) & (tau * v > 0), 0, tau)
            if out is None:
                held.append(
                    (s.qpos[self.bq : self.bq + 3].copy(), s.qvel[self.bv : self.bv + 3].copy())
                )  # last 20 ms in the hand
            if out is None and t >= SETTLE + rel:
                s.eq_active[0] = 0
                out = {
                    "pos": s.qpos[self.bq : self.bq + 3].copy(),
                    "vel": s.qvel[self.bv : self.bv + 3].copy(),
                }
            z0 = s.qpos[self.bq + 2]
            mujoco.mj_step(m, s)
            if out is None:
                peak = np.maximum(peak, np.abs(s.qvel[self.va][R]))
            elif (
                hoop
                and z0 >= hoop[1] > s.qpos[self.bq + 2]
                and np.hypot(*(s.qpos[self.bq : self.bq + 2] - m.body("hoop").pos[:2])) < RIM - 0.02
            ):
                scored = True
            if frame and k % 10 == 0:
                frame(s, t - SETTLE - rel)
        z = s.qpos[3:7]
        up = 1 - 2 * (z[1] ** 2 + z[2] ** 2)
        out.update(
            upright=bool(s.qpos[2] > 0.6 and up > 0.85),
            drift=float(np.hypot(*s.qpos[:2])),
            scored=scored,
            peak=peak,
            held=list(held),
        )
        return out


def cost(o, mode, dist, height):
    x, v = o["pos"], o["vel"]
    bad = 0 if o["upright"] else 6
    if mode == "max":
        return -(v[0] * np.cos(np.pi / 3) + v[2] * np.sin(np.pi / 3)) + abs(v[1]) + bad
    disc = v[2] ** 2 - 2 * G * (height - x[2])
    if disc <= 0 or v[0] <= 0:
        return 10 - v[2] - 0.3 * v[0] + bad
    vz = -np.sqrt(disc)
    t = (v[2] - vz) / G
    miss = np.hypot(x[0] + v[0] * t - dist, x[1] + v[1] * t)
    return (
        miss + 0.3 * max(0, 0.8 + vz / np.hypot(v[0], v[1]) * 0.8) + bad
    )  # a little extra for coming down steeply


def init(a):
    global SIM
    SIM = Sim(*a)


def job(a):
    p, mode, d, h = a
    o = SIM.run(p)
    return cost(o, mode, d, h)


if __name__ == "__main__":
    mode, ball, path = sys.argv[1:4]
    dist, height = map(float, sys.argv[4:6]) if len(sys.argv) > 5 else (2.0, 1.8)
    if mode == "film":
        S = Sim(ball, dist, height)
        r = mujoco.Renderer(S.m, 720, 960)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [dist / 2 + 0.1, 0, 0.6 * height + 0.15]
        cam.distance, cam.elevation, cam.azimuth = max((dist + 2.2) / 1.05, 1.65 * height), -4, 100
        f = subprocess.Popen(
            f"ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s 960x720 -r 50 -i - -pix_fmt yuv420p {sys.argv[6]}".split(),
            stdin=subprocess.PIPE,
        )

        def fr(s, t):
            r.update_scene(s, cam)
            f.stdin.write(r.render().tobytes())

        o = S.run(np.array(json.load(open(path))["params"]), 2.0, fr, (dist, height))
        f.stdin.close()
        f.wait()
        print("scored", o["scored"], "upright", o["upright"])
        sys.exit()
    if (
        mode == "check"
    ):  # small errors in timing (4 ms), arm angles (0.01 rad), motor gains and ball mass (3%)
        S = Sim(ball, dist, height)
        p = np.array(json.load(open(path))["params"])
        rng = np.random.default_rng(1)
        kp, mass, inertia, hit, up = KP.copy(), S.m.body_mass[S.ball], S.m.body_inertia[S.ball].copy(), 0, 0
        for _ in range(100):
            q = p.copy()
            q[15] += rng.normal(0, 0.004)
            q[:14] += rng.normal(0, 0.01, 14)
            KP = kp * rng.uniform(0.97, 1.03)
            f = rng.uniform(0.97, 1.03)
            S.m.body_mass[S.ball], S.m.body_inertia[S.ball] = mass * f, inertia * f
            o = S.run(q, 1.8, None, (dist, height))
            hit += o["scored"]
            up += o["upright"]
        print(f"scored {hit}/100, stayed upright {up}/100")
        sys.exit()
    Sim(ball, dist, height).run(MEAN)  # fail here, not inside the workers
    rng = np.random.default_rng(0)
    mu, sd = MEAN.copy(), STD.copy()
    best = (1e9, None)
    t0 = time.time()
    N = 64
    with mp.get_context("spawn").Pool(2, init, ((ball, dist, height),)) as pool:
        for it in range(40):
            P = mu + sd * rng.standard_normal((N, 16))
            P[0] = mu
            if best[1] is not None:
                P[1] = best[1]
            c = np.array(pool.map(job, [(p, mode, dist, height) for p in P], chunksize=4))
            i = np.argsort(c)
            if c[i[0]] < best[0]:
                best = (c[i[0]], P[i[0]].copy())
            el = P[i[:10]]
            mu, sd = 0.2 * mu + 0.8 * el.mean(0), 0.2 * sd + 0.8 * el.std(0) + 0.01
            if time.time() - t0 > float(os.environ.get("SECS", 50)):
                break
    o = Sim(ball, dist, height).run(best[1], 2.0, None, (dist, height))
    v = np.linalg.norm(o["vel"])
    json.dump({"params": best[1].tolist(), "cost": float(best[0]), "speed": float(v)}, open(path, "w"))
    print(
        f"{ball:5} {mode}: speed {v:.2f} m/s, angle {np.degrees(np.arctan2(o['vel'][2], np.hypot(*o['vel'][:2]))):.0f} deg, release height {o['pos'][2]:.2f} m, upright {o['upright']}, drift {o['drift']:.2f} m, scored {o['scored']} | cost {best[0]:.3f}, {it + 1} rounds, {time.time() - t0:.0f}s | peak joint rad/s {o['peak'].round(0)}"
    )
