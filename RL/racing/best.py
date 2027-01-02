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


def first_guess(track, s):
    """A rough speed for every point: as fast as grip allows round the centre line, braking and accelerating
    gently."""
    kappa = np.abs(track.at(s, "kappa"))
    lift = car.GRIP * 0.5 * car.AIR * car.DOWNFORCE / car.MASS
    speed = np.sqrt(car.GRIP * car.G / np.maximum(kappa - lift, 1e-4)) * 0.8
    speed = np.minimum(speed, car.top_speed())
    gap = np.diff(np.append(s, track.length))
    for _ in range(2):  # twice round, so the lap joins up
        for i in range(len(speed)):
            # accelerating at 4 m/s^2
            speed[i] = min(speed[i], np.sqrt(speed[i - 1] ** 2 + 2 * 4.0 * gap[i - 1]))
        for i in range(len(speed) - 1, -1, -1):
            speed[i] = min(speed[i], np.sqrt(speed[(i + 1) % len(speed)] ** 2 + 2 * 10.0 * gap[i]))  # braking
    return speed


def solve(name, verbose=False, grip=car.GRIP, margin=0.0, out=OUT, starts=4, slip=1.0, power=car.POWER):
    """margin keeps the car that many metres further inside the white lines; grip is what the plan counts on;
    slip is the most any tyre may slide sideways (rad)."""
    track = Track(name)
    N = int(round(track.length / STEP))
    step = track.length / N
    s = np.arange(N) * step
    kappa = track.at(s, "kappa")
    left, right = track.at(s, "left") - car.WIDTH / 2 - margin, track.at(s, "right") - car.WIDTH / 2 - margin
    X, U = ca.SX.sym("x", 6, N), ca.SX.sym("u", 2, N)
    (rates, ds) = car.derivatives(
        *[X[i, :] for i in range(6)], U[0, :], U[1, :], kappa.reshape(1, -1), ca, grip, power
    )
    g_s = ca.vertcat(*rates) / ca.repmat(ds, 6, 1)  # change per metre along the centre line
    following = lambda A: ca.horzcat(A[:, 1:], A[:, :1])  # the next point, wrapping round the lap
    gap = following(X) - X - step / 2 * (g_s + following(g_s))  # trapezoidal rule: must be zero
    lap = ca.sum2(step / ds)
    front = X[5, :] - ca.atan2(X[1, :] + car.FRONT * X[2, :], X[0, :])  # tyre slip
    rear = ca.atan2(X[1, :] - car.REAR * X[2, :], X[0, :])
    scale = np.array([[1 / car.MAX_RATE], [1.0]])
    smooth = ca.sum1(ca.sum2(((following(U) - U) * scale) ** 2))
    unknowns = ca.veccat(X, U)
    weight = ca.SX.sym("weight")  # a little smoothness steadies the solver; then fade it out
    nlp = {"x": unknowns, "p": weight, "f": lap + weight * smooth, "g": ca.veccat(gap, ds, front, rear)}
    inf = np.inf
    everywhere = lambda *limits: np.vstack([np.broadcast_to(limit, N) for limit in limits])
    x_low = everywhere(5.0, -inf, -inf, -right, -1.2, -car.MAX_STEER)  # vx, vy, r, n, mu, delta
    x_high = everywhere(120.0, inf, inf, left, 1.2, car.MAX_STEER)
    u_low, u_high = everywhere(-car.MAX_RATE, -1.0), everywhere(car.MAX_RATE, 1.0)

    def guess(pace, inside):
        """Somewhere to start from: a speed, and how far to lean towards the inside of each corner."""
        v = first_guess(track, s) * pace
        wide = np.convolve(np.tile(kappa, 3), np.ones(21) / 21, "same")[N : 2 * N]
        n = np.clip(inside * wide * 60, -1, 1) * np.where(wide > 0, left, right) * 0.8
        return np.vstack(
            [v, np.zeros(N), kappa * v, n, np.zeros(N), np.clip(car.WHEELBASE * kappa, -0.3, 0.3)]
        ), np.zeros((2, N))

    flat = lambda *a: np.concatenate([np.asarray(x).flatten(order="F") for x in a])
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
    # the solver finds the best lap nearby, so try a few
    for pace, inside in ((1, 0), (0.8, 1), (0.6, 0), (0.9, 0.5))[:starts]:
        solution, more = flat(*guess(pace, inside)), {}
        for smoothing in (1e-2, 1e-4):
            result = solver(
                x0=solution,
                p=smoothing,
                lbx=flat(x_low, u_low),
                ubx=flat(x_high, u_high),
                lbg=np.concatenate([np.zeros(6 * N), np.full(N, 1.0), np.full(2 * N, -slip)]),
                ubg=np.concatenate([np.zeros(6 * N), np.full(N, inf), np.full(2 * N, slip)]),
                **more,
            )
            solution, more = result["x"], {"lam_x0": result["lam_x"], "lam_g0": result["lam_g"]}
        ok = solver.stats()["success"]
        found.append(
            (not ok, float(ca.Function("lap", [unknowns], [lap])(solution)), np.array(solution).flatten())
        )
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
        f"{name:14s} {lap_time:7.2f} s  {track.length / lap_time * 3.6:5.1f} km/h average  "
        f"top {x[0].max() * 3.6:3.0f} km/h  "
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
