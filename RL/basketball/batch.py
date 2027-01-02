"""Many G1s with a ball at once, on a GPU (MuJoCo Warp). The base for whole-body training.

  uv run batch.py check                 compare with ordinary MuJoCo
  uv run batch.py speed 1024 4096 ...   measure robot-steps per second for each number of robots
"""

import sys, time
import os
import mujoco, mujoco_warp as mjw, numpy as np, torch, warp as wp
import throw
from throw import KD, KP, Q0

FINE = int(os.environ.get("FINE", 1))  # 2 = half-size physics steps: slower, needed for very fast throws
DT, SUB = 0.004 / FINE, 5 * FINE  # physics step (s) and physics steps per decision: 50 decisions a second


def simplify(spec):
    """Boxes instead of detailed shapes, and only what matters can touch: feet and floor, ball and body, arms
    and body, left and right. The ball's flight is worked out after release, so it never needs the hoop."""
    Geom = mujoco.mjtGeom
    spec.compiler.fitaabb = True
    feet = 0
    for geom in spec.geoms:
        part, solid = geom.parent.name, geom.contype != 0
        contype = conaffinity = 0
        if geom.name == "floor":
            conaffinity = 1
        elif geom.name == "ball":
            contype = 6
        elif geom.type == Geom.mjGEOM_SPHERE:
            contype = 1
            feet += 1
        elif geom.type == Geom.mjGEOM_MESH and solid:
            geom.type = Geom.mjGEOM_BOX
            geom.group = 3
            left = part.startswith("left")
            if any(k in part for k in ("elbow", "wrist", "hand")):
                contype, conaffinity = (2, 4 | 16) if left else (2 | 16, 4)  # body, ball, other arm
            elif "shoulder" in part:
                conaffinity = 4  # ball
            elif any(k in part for k in ("pelvis", "torso", "hip", "knee")):
                conaffinity = 2  # arms, ball
            if "hip_yaw" in part or "knee" in part:
                contype, conaffinity = (8, 2) if left else (0, 2 | 8)  # other leg
        geom.contype, geom.conaffinity = contype, conaffinity
    assert feet == 8


def model(ball="full", detailed=False):
    mj = throw.build(ball, 60.0, 3.05, None if detailed else simplify)
    # motors as position servos with torque limits: torque = kp*(target-q) - kd*dq
    mj.actuator_gaintype[:29] = mujoco.mjtGain.mjGAIN_FIXED
    mj.actuator_biastype[:29] = mujoco.mjtBias.mjBIAS_AFFINE
    mj.actuator_gainprm[:29, 0] = KP
    mj.actuator_biasprm[:29, 1] = -KP
    mj.actuator_biasprm[:29, 2] = -KD
    mj.actuator_forcerange[:29] = mj.actuator_ctrlrange[:29]
    mj.actuator_forcelimited[:29] = 1
    mj.actuator_ctrllimited[:29] = 0
    mj.opt.timestep = DT
    mj.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    mj.opt.iterations = 20
    mj.opt.ls_iterations = 20
    return mj


def start(model):
    data = mujoco.MjData(model)
    joints = model.actuator_trnid[:29, 0]
    ball = model.body("ball").id
    at = model.jnt_qposadr[model.body_jntadr[ball]]
    hand = model.body("right_rubber_hand").id
    data.qpos[2], data.qpos[3] = 0.78, 1
    data.qpos[model.jnt_qposadr[joints]] = Q0
    mujoco.mj_forward(model, data)
    data.qpos[at : at + 3] = data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ model.eq_data[0][3:6]
    data.qpos[at + 3 : at + 7] = data.xquat[hand]
    data.ctrl[:29] = Q0
    mujoco.mj_forward(model, data)
    return data


class Batch:
    def __init__(self, n, device):
        self.mj = model()
        self.d0 = start(self.mj)
        with wp.ScopedDevice(device):
            self.m = mjw.put_model(self.mj)
            self.d = mjw.put_data(self.mj, self.d0, nworld=n, nconmax=40, njmax=220)
        self.device = device
        self.qpos, self.qvel, self.ctrl = (wp.to_torch(getattr(self.d, k)) for k in ("qpos", "qvel", "ctrl"))
        with wp.ScopedDevice(device), wp.ScopedCapture() as c:
            mjw.step(self.m, self.d)
        self.graph = getattr(c, "graph", None)

    def physics(self):
        with wp.ScopedDevice(self.device):
            if self.graph is not None and wp.get_device(self.device).is_cuda:
                wp.capture_launch(self.graph)
            else:
                mjw.step(self.m, self.d)


def worker(k, workers, names, n, go, done):
    """Steps its share of the robots in ordinary MuJoCo, with the detailed body."""
    from multiprocessing import shared_memory

    mj = model(detailed=True)
    keep = [shared_memory.SharedMemory(name=x) for x in names]
    nq, nv = mj.nq, mj.nv
    part = range(k * n // workers, (k + 1) * n // workers)
    shape = (n, nq), (n, nv), (n, mj.nu), (n, 1), (n, 1), (n, 1), (n, mj.nu)
    qpos, qvel, ctrl, eq, mass, touch, force = (np.ndarray(s, np.float32, x.buf) for s, x in zip(shape, keep))
    ball = mj.body("ball").id
    mass0, inertia0 = float(mj.body_mass[ball]), mj.body_inertia[ball].copy()
    robot = mj.body_rootid[mj.geom_bodyid] == mj.body("pelvis").id
    name = [mj.body(b).name for b in mj.geom_bodyid]
    mover = np.array([x == "ball" or any(k in x for k in ("elbow", "wrist", "hand")) for x in name])
    rest = robot & ~mover
    data = {i: mujoco.MjData(mj) for i in part}
    while True:
        go.acquire()
        for i in part:
            robot_data = data[i]
            robot_data.qpos[:] = qpos[i]
            robot_data.qvel[:] = qvel[i]
            robot_data.ctrl[:] = ctrl[i]
            robot_data.eq_active[0] = eq[i, 0] > 0.5
            mj.body_mass[ball] = mass0 * mass[i, 0]
            mj.body_inertia[ball] = inertia0 * mass[i, 0]
            mujoco.mj_step(mj, robot_data)
            qpos[i] = robot_data.qpos
            qvel[i] = robot_data.qvel
            force[i] = robot_data.actuator_force
            if robot_data.ncon:  # is the ball or an arm leaning on the rest of the body?
                geoms = robot_data.contact.geom
                one, other = geoms[:, 0], geoms[:, 1]
                touch[i, 0] = ((mover[one] & rest[other]) | (mover[other] & rest[one])).sum()
            else:
                touch[i, 0] = 0
        done.release()


class Detailed:
    """The same interface as Batch, on the CPU with ordinary MuJoCo and the detailed body: slower, but no
    simplified shapes."""

    def __init__(self, n, workers=8):
        import multiprocessing as mp
        from multiprocessing import shared_memory

        self.mj = mj = model(detailed=True)
        self.d0 = start(mj)
        context = mp.get_context("spawn")
        self.mem = []
        tensors = []
        for width in (mj.nq, mj.nv, mj.nu, 1, 1, 1, mj.nu):
            shared = shared_memory.SharedMemory(create=True, size=n * width * 4)
            self.mem.append(shared)
            array = np.ndarray((n, width), np.float32, shared.buf)
            array[:] = 0
            tensors.append(torch.from_numpy(array))
        self.qpos, self.qvel, self.ctrl, self.eq, self.mass, self.touch, self.force = tensors
        self.eq[:] = 1
        self.mass[:] = 1
        self.qpos[:] = torch.tensor(self.d0.qpos, dtype=torch.float32)
        self.go = [context.Semaphore(0) for _ in range(workers)]
        self.done = context.Semaphore(0)
        self.P = [
            context.Process(
                target=worker,
                args=(k, workers, [s.name for s in self.mem], n, self.go[k], self.done),
                daemon=True,
            )
            for k in range(workers)
        ]
        for p in self.P:
            p.start()

    def physics(self):
        for g in self.go:
            g.release()
        for _ in self.go:
            while not self.done.acquire(timeout=60):
                if not all(p.is_alive() for p in self.P):
                    raise RuntimeError("a simulation worker stopped")

    def close(self):
        for p in self.P:
            p.terminate()
            p.join()
        for s in self.mem:
            s.unlink()


def check():
    batch = Batch(4, "cpu")
    plain = mujoco.MjData(batch.mj)
    begin = start(batch.mj)
    plain.qpos[:] = begin.qpos
    mujoco.mj_forward(batch.mj, plain)
    batch.qpos[:] = torch.tensor(begin.qpos, dtype=torch.float32)
    batch.qvel[:] = 0
    rng = np.random.default_rng(0)
    target = Q0.copy()
    for step in range(100):
        if step % SUB == 0:
            target = Q0 + rng.normal(0, 0.15, 29)
        plain.ctrl[:29] = target
        batch.ctrl[:, :29] = torch.tensor(target, dtype=torch.float32)
        mujoco.mj_step(batch.mj, plain)
        batch.physics()
        if (step + 1) % 25 == 0:
            print(
                f"after {(step + 1) * DT:.1f} s: largest joint/position difference "
                f"{np.abs(batch.qpos[0].numpy() - plain.qpos).max():.4f}, "
                f"pelvis height {plain.qpos[2]:.3f} vs {batch.qpos[0, 2]:.3f}"
            )


def speed(sizes, secs=8):
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(torch.cuda.get_device_name() if dev != "cpu" else "cpu", flush=True)
    for n in sizes:
        t = time.time()
        batch = Batch(n, dev)
        target = torch.tensor(Q0, dtype=torch.float32, device=dev)

        def step():
            batch.ctrl[:, :29] = target + 0.1 * torch.randn(n, 29, device=dev)
            for _ in range(SUB):
                batch.physics()

        step()
        wp.synchronize()
        built = time.time() - t
        t = time.time()
        rounds = 0
        while time.time() - t < secs:
            step()
            wp.synchronize()
            rounds += 1
        elapsed = time.time() - t
        ok = torch.isfinite(batch.qpos).all(1).float().mean().item()
        mem = torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0] if dev != "cpu" else 0
        print(
            f"{n:6d} robots: {rounds * n / elapsed:12,.0f} decisions/s  ({rounds / elapsed:.0f} rounds/s, "
            f"setup {built:.0f}s, GPU memory {mem / 1e9:.1f} GB, valid {ok:.0%})",
            flush=True,
        )
        del batch


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else speed([int(x) for x in sys.argv[2:]])
