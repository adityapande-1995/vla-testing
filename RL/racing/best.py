"""The fastest possible lap, worked out by optimisation instead of learnt: the yardstick for the learning driver.

  uv run best.py TRACK [TRACK ...]   solve, print the lap time and save best/TRACK.npz
  uv run best.py all                 every track

It uses the same car equations as drive.py and finds the steering and pedal at every 3 m that minimise the lap time,
for a flying lap (it starts the way it ends). The solver is IPOPT, through CasADi.
"""

import sys, time
from pathlib import Path
import casadi as ca, numpy as np
import car
from track import ALL, Track

STEP = 3.0  # metres between points on the lap
OUT = Path(__file__).parent / "best"


def first_guess(t, s):
    """A rough speed for every point: as fast as grip allows round the centre line, braking and accelerating gently."""
    k = np.abs(t.at(s, "kappa"))
    lift = car.GRIP * 0.5 * car.AIR * car.DOWNFORCE / car.MASS
    v = np.sqrt(car.GRIP * car.G / np.maximum(k - lift, 1e-4)) * 0.8
    v = np.minimum(v, car.top_speed())
    h = np.diff(np.append(s, t.length))
    for _ in range(2):  # twice round, so the lap joins up
        for i in range(len(v)):
            v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * 4.0 * h[i - 1]))  # accelerating at 4 m/s^2
        for i in range(len(v) - 1, -1, -1):
            v[i] = min(v[i], np.sqrt(v[(i + 1) % len(v)] ** 2 + 2 * 10.0 * h[i]))  # braking
    return v


def solve(name, verbose=False, grip=car.GRIP, margin=0.0, out=OUT, starts=4, slip=1.0, power=car.POWER):
    """margin keeps the car that many metres further inside the white lines; grip is what the plan counts on;
    slip is the most any tyre may slide sideways (rad)."""
    t = Track(name)
    N = int(round(t.length / STEP))
    h = t.length / N
    s = np.arange(N) * h
    kappa = t.at(s, "kappa")
    left, right = t.at(s, "left") - car.WIDTH / 2 - margin, t.at(s, "right") - car.WIDTH / 2 - margin
    X, U = ca.SX.sym("x", 6, N), ca.SX.sym("u", 2, N)
    (d, ds) = car.derivatives(
        *[X[i, :] for i in range(6)], U[0, :], U[1, :], kappa.reshape(1, -1), ca, grip, power
    )
    g_s = ca.vertcat(*d) / ca.repmat(ds, 6, 1)  # change per metre along the centre line
    nxt = lambda A: ca.horzcat(A[:, 1:], A[:, :1])  # the next point, wrapping round the lap
    gap = nxt(X) - X - h / 2 * (g_s + nxt(g_s))  # trapezoidal rule: must be zero
    lap = ca.sum2(h / ds)
    front, rear = (
        X[5, :] - ca.atan2(X[1, :] + car.FRONT * X[2, :], X[0, :]),
        ca.atan2(X[1, :] - car.REAR * X[2, :], X[0, :]),
    )  # tyre slip
    scale = np.array([[1 / car.MAX_RATE], [1.0]])
    smooth = ca.sum1(ca.sum2(((nxt(U) - U) * scale) ** 2))
    w = ca.veccat(X, U)
    weight = ca.SX.sym("weight")  # a little smoothness steadies the solver; then fade it out
    nlp = {"x": w, "p": weight, "f": lap + weight * smooth, "g": ca.veccat(gap, ds, front, rear)}
    inf = np.inf
    lo = np.vstack(
        [
            np.full(N, 5.0),
            -inf * np.ones(N),
            -inf * np.ones(N),
            -right,
            np.full(N, -1.2),
            np.full(N, -car.MAX_STEER),
        ]
    )
    hi = np.vstack(
        [
            np.full(N, 120.0),
            inf * np.ones(N),
            inf * np.ones(N),
            left,
            np.full(N, 1.2),
            np.full(N, car.MAX_STEER),
        ]
    )
    ulo, uhi = (
        np.vstack([np.full(N, -car.MAX_RATE), -np.ones(N)]),
        np.vstack([np.full(N, car.MAX_RATE), np.ones(N)]),
    )

    def guess(pace, inside):
        """Somewhere to start from: a speed, and how far to lean towards the inside of each corner."""
        v = first_guess(t, s) * pace
        wide = np.convolve(np.tile(kappa, 3), np.ones(21) / 21, "same")[N : 2 * N]
        n = np.clip(inside * wide * 60, -1, 1) * np.where(wide > 0, left, right) * 0.8
        return np.vstack(
            [v, np.zeros(N), kappa * v, n, np.zeros(N), np.clip(car.WHEELBASE * kappa, -0.3, 0.3)]
        ), np.zeros((2, N))

    vec = lambda *a: np.concatenate([np.asarray(x).flatten(order="F") for x in a])
    solver = ca.nlpsol(
        "lap",
        "ipopt",
        nlp,
        {
            "ipopt": {"print_level": 0, "sb": "yes", "max_iter": 600, "tol": 1e-6, "mu_strategy": "adaptive"},
            "print_time": False,
        },
    )
    t0 = time.time()
    found = []
    for pace, inside in ((1, 0), (0.8, 1), (0.6, 0), (0.9, 0.5))[
        :starts
    ]:  # the solver finds the best lap nearby, so try a few
        z, more = vec(*guess(pace, inside)), {}
        for k in (1e-2, 1e-4):
            r = solver(
                x0=z,
                p=k,
                lbx=vec(lo, ulo),
                ubx=vec(hi, uhi),
                lbg=np.concatenate([np.zeros(6 * N), np.full(N, 1.0), np.full(2 * N, -slip)]),
                ubg=np.concatenate([np.zeros(6 * N), np.full(N, inf), np.full(2 * N, slip)]),
                **more,
            )
            z, more = r["x"], {"lam_x0": r["lam_x"], "lam_g0": r["lam_g"]}
        ok = solver.stats()["success"]
        found.append((not ok, float(ca.Function("lap", [w], [lap])(z)), np.array(z).flatten()))
        if verbose:
            print(pace, inside, found[-1][:2], f"{time.time() - t0:.0f} s", flush=True)
    bad, lap_time, sol = min(found, key=lambda f: f[:2])
    ok = not bad
    x, u = sol[: 6 * N].reshape(N, 6).T, sol[6 * N :].reshape(N, 2).T
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / f"{name}.npz",
        s=s,
        vx=x[0],
        vy=x[1],
        r=x[2],
        n=x[3],
        mu=x[4],
        delta=x[5],
        rate=u[0],
        pedal=u[1],
        lap=lap_time,
        solved=ok,
    )
    print(
        f"{name:14s} {lap_time:7.2f} s  {t.length / lap_time * 3.6:5.1f} km/h average  top {x[0].max() * 3.6:3.0f} km/h  "
        f"{'solved' if ok else 'NOT SOLVED'}  ({time.time() - t0:.0f} s)",
        flush=True,
    )
    return lap_time


if __name__ == "__main__":
    names = ALL if sys.argv[1:] == ["all"] else sys.argv[1:]
    if not names:
        print(__doc__)
    for n in names:
        solve(n)
