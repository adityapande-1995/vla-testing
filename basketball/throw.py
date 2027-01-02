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

# radius m, mass kg (sizes 3, 5, 7)
BALLS = {"mini": (0.089, 0.30), "kids": (0.110, 0.48), "full": (0.120, 0.62)}
RIM = 0.2286
DT = 0.002
G = 9.81
LEG = [150, 150, 150, 300, 40, 40]
ARM = [50, 50, 80, 80, 40, 40, 40]
KP = np.array(LEG * 2 + [250] * 3 + ARM * 2, float)
KD = np.array([2, 2, 2, 4, 2, 2] * 2 + [5] * 3 + [3, 3, 3, 3, 1.5, 1.5, 1.5] * 2)
# rad/s, from the G1 URDF
VMAX = np.array([32, 20, 32, 20, 37, 37] * 2 + [32, 37, 37] + [37, 37, 37, 37, 37, 22, 22] * 2, float)
Q0 = np.zeros(29)
Q0[[0, 6]] = -0.1
Q0[[3, 9]] = 0.3
Q0[[4, 10]] = -0.2
R = slice(22, 29)
SETTLE = 0.9
# 7 wind-up angles, 7 end angles (shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw), swing time,
# release time
MEAN = np.array([-2.6, -0.2, 0, -0.4, 0, 0, 0, -1.5, -0.2, 0, 1.3, 0, 0, 0, 0.20, 0.22])
STD = np.array([0.6, 0.3, 0.6, 0.6, 0.7, 0.6, 0.6] * 2 + [0.08, 0.08])


def build(ball, dist=2.0, height=1.8, tune=None):
    radius, mass = BALLS[ball]
    root = snapshot_download(
        "lerobot/unitree-g1-mujoco",
        revision="b00f8b114c3d5d98b44b7ad0285d631af73f4bc5",
        allow_patterns=["assets/scene_29dof.xml", "assets/g1_29dof_no_hand.xml", "assets/meshes/*"],
    )
    spec = mujoco.MjSpec.from_file(root + "/assets/scene_29dof.xml")
    world = spec.worldbody
    Geom = mujoco.mjtGeom
    for site in list(spec.sites):
        if site.name.endswith("marker"):
            site.rgba = [0, 0, 0, 0]
    body = world.add_body(name="ball", pos=[0.5, 0, 1])
    body.add_freejoint()
    body.add_geom(
        name="ball",
        type=Geom.mjGEOM_SPHERE,
        size=[radius, 0, 0],
        mass=mass,
        rgba=[0.95, 0.45, 0.1, 1],
        solref=[-6000, -12],
        condim=4,
    )
    orange = [0.95, 0.25, 0.1, 1]
    world = world.add_body(name="hoop", pos=[dist, 0, 0])  # its own body, so it can be moved
    for i in range(24):
        angle, next_angle = 2 * np.pi * i / 24, 2 * np.pi * (i + 1) / 24
        world.add_geom(
            type=Geom.mjGEOM_CAPSULE,
            size=[0.009, 0, 0],
            rgba=orange,
            fromto=[
                RIM * np.cos(angle),
                RIM * np.sin(angle),
                height,
                RIM * np.cos(next_angle),
                RIM * np.sin(next_angle),
                height,
            ],
        )
    world.add_geom(
        type=Geom.mjGEOM_BOX,
        size=[0.015, 0.55, 0.35],
        pos=[RIM + 0.12, 0, height + 0.28],
        rgba=[0.95, 0.95, 0.98, 0.75],
    )
    world.add_geom(type=Geom.mjGEOM_BOX, size=[0.05, 0.03, 0.01], pos=[RIM + 0.055, 0, height], rgba=orange)
    world.add_geom(
        type=Geom.mjGEOM_CYLINDER,
        size=[0.05, height / 2, 0],
        pos=[RIM + 0.3, 0, height / 2],
        rgba=[0.3, 0.3, 0.35, 1],
    )
    spec.add_equality(
        type=mujoco.mjtEq.mjEQ_WELD,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        name1="right_rubber_hand",
        name2="ball",
        solref=[0.005, 1],
    )
    for name in ("right_rubber_hand", "right_wrist_yaw_link", "right_wrist_pitch_link"):
        spec.add_exclude(bodyname1=name, bodyname2="ball")
    if tune:
        tune(spec)
    model = spec.compile()
    model.opt.timestep = DT
    model.vis.global_.offwidth, model.vis.global_.offheight = 960, 720
    # anchor, ball centre in the hand's frame, rotation, torque scale
    model.eq_data[0, :11] = [0, 0, 0, 0.11, 0.02 + radius, 0.01, 1, 0, 0, 0, 1]
    return model


class Sim:
    def __init__(self, *a):
        self.m = model = build(*a)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.net = ort.InferenceSession(
            hf_hub_download(
                "nepyope/GR00T-WholeBodyControl_g1",
                "GR00T-WholeBodyControl-Balance.onnx",
                revision="7bb8a672f5a4213c9261ea5ac1f3f034f5078638",
            ),
            options,
            providers=["CPUExecutionProvider"],
        )
        joints = model.actuator_trnid[:29, 0]
        self.qa, self.va, self.rng = (
            model.jnt_qposadr[joints],
            model.jnt_dofadr[joints],
            model.jnt_range[joints],
        )
        self.hand = model.body("right_rubber_hand").id
        self.ball = model.body("ball").id
        ball_joint = model.body_jntadr[self.ball]
        self.bq, self.bv = model.jnt_qposadr[ball_joint], model.jnt_dofadr[ball_joint]
        self.lim = model.actuator_ctrlrange[:29, 1]

    def place(self, dist, side):
        """Move the hoop: distance in metres, angle to the side in radians. Returns its centre (x, y)."""
        hoop = self.m.body("hoop").id
        self.m.body_pos[hoop] = [dist * np.cos(side), dist * np.sin(side), 0]
        self.m.body_quat[hoop] = [np.cos(side / 2), 0, 0, np.sin(side / 2)]
        return self.m.body_pos[hoop][:2].copy()

    def run(self, p, after=1.0, frame=None, hoop=None):
        model = self.m
        data = mujoco.MjData(model)
        wind, end = np.clip(p[:7], *self.rng[R].T), np.clip(p[7:14], *self.rng[R].T)
        swing, release = np.clip(p[14], 0.06, 0.6), np.clip(p[15], 0.04, 0.6)
        data.qpos[2], data.qpos[3] = 0.78, 1
        data.qpos[self.qa] = Q0
        mujoco.mj_forward(model, data)
        data.qpos[self.bq : self.bq + 3] = (
            data.xpos[self.hand] + data.xmat[self.hand].reshape(3, 3) @ model.eq_data[0][3:6]
        )
        data.qpos[self.bq + 3 : self.bq + 7] = data.xquat[self.hand]
        history = deque([np.zeros(86, np.float32)] * 6, maxlen=6)
        act = np.zeros(15, np.float32)
        target = Q0.copy()
        out = None
        scored = False
        peak = np.zeros(7)
        held = deque(maxlen=11)
        for step in range(int((SETTLE + release + after) / DT)):
            t = step * DT
            if step % 10 == 0:
                w, x, y, z = data.qpos[3:7]
                gravity = [2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)]
                history.append(
                    np.concatenate(
                        [
                            [0, 0, 0, 0.74, 0, 0, 0],
                            data.qvel[3:6] * 0.25,
                            gravity,
                            data.qpos[self.qa] - Q0,
                            data.qvel[self.va] * 0.05,
                            act,
                        ]
                    ).astype(np.float32)
                )
                inputs = {self.net.get_inputs()[0].name: np.concatenate(history)[None]}
                act = self.net.run(None, inputs)[0].squeeze()
                target[:15] = Q0[:15] + act * 0.25
            a = min(1, t / 0.6)
            target[R] = (
                wind * (a * a * (3 - 2 * a))
                if t < SETTLE
                else wind + (end - wind) * min(1, (t - SETTLE) / swing)
            )
            v = data.qvel[self.va]
            tau = np.clip(KP * (target - data.qpos[self.qa]) - KD * v, -self.lim, self.lim)
            data.ctrl[:29] = np.where((np.abs(v) > VMAX) & (tau * v > 0), 0, tau)
            if out is None:
                # last 20 ms in the hand
                held.append(
                    (data.qpos[self.bq : self.bq + 3].copy(), data.qvel[self.bv : self.bv + 3].copy())
                )
            if out is None and t >= SETTLE + release:
                data.eq_active[0] = 0
                out = {
                    "pos": data.qpos[self.bq : self.bq + 3].copy(),
                    "vel": data.qvel[self.bv : self.bv + 3].copy(),
                }
            height_before = data.qpos[self.bq + 2]
            mujoco.mj_step(model, data)
            if out is None:
                peak = np.maximum(peak, np.abs(data.qvel[self.va][R]))
            elif (
                hoop
                and height_before >= hoop[1] > data.qpos[self.bq + 2]
                and np.hypot(*(data.qpos[self.bq : self.bq + 2] - model.body("hoop").pos[:2])) < RIM - 0.02
            ):
                scored = True
            if frame and step % 10 == 0:
                frame(data, t - SETTLE - release)
        z = data.qpos[3:7]
        up = 1 - 2 * (z[1] ** 2 + z[2] ** 2)
        out.update(
            upright=bool(data.qpos[2] > 0.6 and up > 0.85),
            drift=float(np.hypot(*data.qpos[:2])),
            scored=scored,
            peak=peak,
            held=list(held),
        )
        return out


def cost(result, mode, dist, height):
    x, v = result["pos"], result["vel"]
    bad = 0 if result["upright"] else 6
    if mode == "max":
        return -(v[0] * np.cos(np.pi / 3) + v[2] * np.sin(np.pi / 3)) + abs(v[1]) + bad
    disc = v[2] ** 2 - 2 * G * (height - x[2])
    if disc <= 0 or v[0] <= 0:
        return 10 - v[2] - 0.3 * v[0] + bad
    vz = -np.sqrt(disc)
    t = (v[2] - vz) / G
    miss = np.hypot(x[0] + v[0] * t - dist, x[1] + v[1] * t)
    # a little extra for coming down steeply
    return miss + 0.3 * max(0, 0.8 + vz / np.hypot(v[0], v[1]) * 0.8) + bad


def init(a):
    global SIM
    SIM = Sim(*a)


def job(a):
    p, mode, dist, height = a
    result = SIM.run(p)
    return cost(result, mode, dist, height)


if __name__ == "__main__":
    mode, ball, path = sys.argv[1:4]
    dist, height = map(float, sys.argv[4:6]) if len(sys.argv) > 5 else (2.0, 1.8)
    if mode == "film":
        sim = Sim(ball, dist, height)
        renderer = mujoco.Renderer(sim.m, 720, 960)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [dist / 2 + 0.1, 0, 0.6 * height + 0.15]
        cam.distance, cam.elevation, cam.azimuth = max((dist + 2.2) / 1.05, 1.65 * height), -4, 100
        command = "ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s 960x720 -r 50 -i - -pix_fmt yuv420p"
        ffmpeg = subprocess.Popen([*command.split(), *sys.argv[6].split()], stdin=subprocess.PIPE)

        def add_frame(data, t):
            renderer.update_scene(data, cam)
            ffmpeg.stdin.write(renderer.render().tobytes())

        result = sim.run(np.array(json.load(open(path))["params"]), 2.0, add_frame, (dist, height))
        ffmpeg.stdin.close()
        ffmpeg.wait()
        print("scored", result["scored"], "upright", result["upright"])
        sys.exit()
    # small errors in timing (4 ms), arm angles (0.01 rad), motor gains and ball mass (3%)
    if mode == "check":
        sim = Sim(ball, dist, height)
        params = np.array(json.load(open(path))["params"])
        rng = np.random.default_rng(1)
        kp, mass, inertia = KP.copy(), sim.m.body_mass[sim.ball], sim.m.body_inertia[sim.ball].copy()
        hit = up = 0
        for _ in range(100):
            shaken = params.copy()
            shaken[15] += rng.normal(0, 0.004)
            shaken[:14] += rng.normal(0, 0.01, 14)
            KP = kp * rng.uniform(0.97, 1.03)
            factor = rng.uniform(0.97, 1.03)
            sim.m.body_mass[sim.ball], sim.m.body_inertia[sim.ball] = mass * factor, inertia * factor
            result = sim.run(shaken, 1.8, None, (dist, height))
            hit += result["scored"]
            up += result["upright"]
        print(f"scored {hit}/100, stayed upright {up}/100")
        sys.exit()
    Sim(ball, dist, height).run(MEAN)  # fail here, not inside the workers
    rng = np.random.default_rng(0)
    mu, sd = MEAN.copy(), STD.copy()
    best = 1e9, None
    t0 = time.time()
    count = 64
    with mp.get_context("spawn").Pool(2, init, ((ball, dist, height),)) as pool:
        for it in range(40):
            tries = mu + sd * rng.standard_normal((count, 16))
            tries[0] = mu
            if best[1] is not None:
                tries[1] = best[1]
            costs = np.array(pool.map(job, [(p, mode, dist, height) for p in tries], chunksize=4))
            order = np.argsort(costs)
            if costs[order[0]] < best[0]:
                best = costs[order[0]], tries[order[0]].copy()
            elite = tries[order[:10]]
            mu, sd = 0.2 * mu + 0.8 * elite.mean(0), 0.2 * sd + 0.8 * elite.std(0) + 0.01
            if time.time() - t0 > float(os.environ.get("SECS", 50)):
                break
    result = Sim(ball, dist, height).run(best[1], 2.0, None, (dist, height))
    v = np.linalg.norm(result["vel"])
    angle = np.degrees(np.arctan2(result["vel"][2], np.hypot(*result["vel"][:2])))
    json.dump({"params": best[1].tolist(), "cost": float(best[0]), "speed": float(v)}, open(path, "w"))
    print(
        f"{ball:5} {mode}: speed {v:.2f} m/s, angle {angle:.0f} deg, release height {result['pos'][2]:.2f} m, "
        f"upright {result['upright']}, drift {result['drift']:.2f} m, scored {result['scored']} | "
        f"cost {best[0]:.3f}, {it + 1} rounds, {time.time() - t0:.0f}s | peak joint rad/s {result['peak'].round(0)}"
    )
