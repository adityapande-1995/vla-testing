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


def simplify(s):
    """Boxes instead of detailed shapes, and only what matters can touch: feet and floor, ball and body, arms and body, left and right.
    The ball's flight is worked out after release, so it never needs the hoop."""
    GT = mujoco.mjtGeom
    s.compiler.fitaabb = True
    feet = 0
    for g in s.geoms:
        part, solid = g.parent.name, g.contype != 0
        ct = ca = 0
        if g.name == "floor":
            ca = 1
        elif g.name == "ball":
            ct = 6
        elif g.type == GT.mjGEOM_SPHERE:
            ct = 1
            feet += 1
        elif g.type == GT.mjGEOM_MESH and solid:
            g.type = GT.mjGEOM_BOX
            g.group = 3
            left = part.startswith("left")
            if any(k in part for k in ("elbow", "wrist", "hand")):
                ct, ca = (2, 4 | 16) if left else (2 | 16, 4)  # body, ball, other arm
            elif "shoulder" in part:
                ca = 4  # ball
            elif any(k in part for k in ("pelvis", "torso", "hip", "knee")):
                ca = 2  # arms, ball
            if "hip_yaw" in part or "knee" in part:
                ct, ca = (8, 2) if left else (0, 2 | 8)  # other leg
        g.contype, g.conaffinity = ct, ca
    assert feet == 8


def model(ball="full", detailed=False):
    m = throw.build(ball, 60.0, 3.05, None if detailed else simplify)
    # motors as position servos with torque limits: torque = kp*(target-q) - kd*dq
    m.actuator_gaintype[:29] = mujoco.mjtGain.mjGAIN_FIXED
    m.actuator_biastype[:29] = mujoco.mjtBias.mjBIAS_AFFINE
    m.actuator_gainprm[:29, 0] = KP
    m.actuator_biasprm[:29, 1] = -KP
    m.actuator_biasprm[:29, 2] = -KD
    m.actuator_forcerange[:29] = m.actuator_ctrlrange[:29]
    m.actuator_forcelimited[:29] = 1
    m.actuator_ctrllimited[:29] = 0
    m.opt.timestep = DT
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.iterations = 20
    m.opt.ls_iterations = 20
    return m


def start(m):
    d = mujoco.MjData(m)
    j = m.actuator_trnid[:29, 0]
    b = m.body("ball").id
    q = m.jnt_qposadr[m.body_jntadr[b]]
    h = m.body("right_rubber_hand").id
    d.qpos[2], d.qpos[3] = 0.78, 1
    d.qpos[m.jnt_qposadr[j]] = Q0
    mujoco.mj_forward(m, d)
    d.qpos[q : q + 3] = d.xpos[h] + d.xmat[h].reshape(3, 3) @ m.eq_data[0][3:6]
    d.qpos[q + 3 : q + 7] = d.xquat[h]
    d.ctrl[:29] = Q0
    mujoco.mj_forward(m, d)
    return d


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
            wp.capture_launch(self.graph) if self.graph is not None and wp.get_device(
                self.device
            ).is_cuda else mjw.step(self.m, self.d)


def worker(k, workers, names, n, go, done):
    """Steps its share of the robots in ordinary MuJoCo, with the detailed body."""
    from multiprocessing import shared_memory

    m = model(detailed=True)
    keep = [shared_memory.SharedMemory(name=x) for x in names]
    nq, nv = m.nq, m.nv
    part = range(k * n // workers, (k + 1) * n // workers)
    shape = ((n, nq), (n, nv), (n, m.nu), (n, 1), (n, 1), (n, 1), (n, m.nu))
    qpos, qvel, ctrl, eq, mass, touch, force = (np.ndarray(s, np.float32, x.buf) for s, x in zip(shape, keep))
    ball = m.body("ball").id
    M0, I0 = float(m.body_mass[ball]), m.body_inertia[ball].copy()
    robot = m.body_rootid[m.geom_bodyid] == m.body("pelvis").id
    name = [m.body(b).name for b in m.geom_bodyid]
    mover = np.array([x == "ball" or any(k in x for k in ("elbow", "wrist", "hand")) for x in name])
    rest = robot & ~mover
    D = {i: mujoco.MjData(m) for i in part}
    while True:
        go.acquire()
        for i in part:
            d = D[i]
            d.qpos[:] = qpos[i]
            d.qvel[:] = qvel[i]
            d.ctrl[:] = ctrl[i]
            d.eq_active[0] = eq[i, 0] > 0.5
            m.body_mass[ball] = M0 * mass[i, 0]
            m.body_inertia[ball] = I0 * mass[i, 0]
            mujoco.mj_step(m, d)
            qpos[i] = d.qpos
            qvel[i] = d.qvel
            force[i] = d.actuator_force
            if d.ncon:  # is the ball or an arm leaning on the rest of the body?
                g = d.contact.geom
                x, y = g[:, 0], g[:, 1]
                touch[i, 0] = ((mover[x] & rest[y]) | (mover[y] & rest[x])).sum()
            else:
                touch[i, 0] = 0
        done.release()


class Detailed:
    """The same interface as Batch, on the CPU with ordinary MuJoCo and the detailed body: slower, but no simplified shapes."""

    def __init__(self, n, workers=8):
        import multiprocessing as mp
        from multiprocessing import shared_memory

        self.mj = m = model(detailed=True)
        self.d0 = start(m)
        c = mp.get_context("spawn")
        self.mem = []
        T = []
        for w in (m.nq, m.nv, m.nu, 1, 1, 1, m.nu):
            s = shared_memory.SharedMemory(create=True, size=n * w * 4)
            self.mem.append(s)
            a = np.ndarray((n, w), np.float32, s.buf)
            a[:] = 0
            T.append(torch.from_numpy(a))
        self.qpos, self.qvel, self.ctrl, self.eq, self.mass, self.touch, self.force = T
        self.eq[:] = 1
        self.mass[:] = 1
        self.qpos[:] = torch.tensor(self.d0.qpos, dtype=torch.float32)
        self.go = [c.Semaphore(0) for _ in range(workers)]
        self.done = c.Semaphore(0)
        self.P = [
            c.Process(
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
    B = Batch(4, "cpu")
    c = mujoco.MjData(B.mj)
    s = start(B.mj)
    c.qpos[:] = s.qpos
    mujoco.mj_forward(B.mj, c)
    B.qpos[:] = torch.tensor(s.qpos, dtype=torch.float32)
    B.qvel[:] = 0
    rng = np.random.default_rng(0)
    a = Q0.copy()
    for k in range(100):
        if k % SUB == 0:
            a = Q0 + rng.normal(0, 0.15, 29)
        c.ctrl[:29] = a
        B.ctrl[:, :29] = torch.tensor(a, dtype=torch.float32)
        mujoco.mj_step(B.mj, c)
        B.physics()
        if (k + 1) % 25 == 0:
            print(
                f"after {(k + 1) * DT:.1f} s: largest joint/position difference {np.abs(B.qpos[0].numpy() - c.qpos).max():.4f}, pelvis height {c.qpos[2]:.3f} vs {B.qpos[0, 2]:.3f}"
            )


def speed(sizes, secs=8):
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(torch.cuda.get_device_name() if dev != "cpu" else "cpu", flush=True)
    for n in sizes:
        t = time.time()
        B = Batch(n, dev)
        tgt = torch.tensor(Q0, dtype=torch.float32, device=dev)

        def step():
            B.ctrl[:, :29] = tgt + 0.1 * torch.randn(n, 29, device=dev)
            for _ in range(SUB):
                B.physics()

        step()
        wp.synchronize()
        built = time.time() - t
        t = time.time()
        k = 0
        while time.time() - t < secs:
            step()
            wp.synchronize()
            k += 1
        el = time.time() - t
        ok = torch.isfinite(B.qpos).all(1).float().mean().item()
        mem = torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0] if dev != "cpu" else 0
        print(
            f"{n:6d} robots: {k * n / el:12,.0f} decisions/s  ({k / el:.0f} rounds/s, setup {built:.0f}s, GPU memory {mem / 1e9:.1f} GB, valid {ok:.0%})",
            flush=True,
        )
        del B


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else speed([int(x) for x in sys.argv[2:]])
