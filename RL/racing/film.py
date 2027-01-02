"""Watch a lap.

  uv run film.py lap  POLICY.pt TRACK VIDEO.mp4 [FROM_M TO_M]   3D chase view, racing the fastest possible lap as a ghost
  uv run film.py race POLICY.pt TRACK VIDEO.mp4                 the policy, the LQR driver and the fastest possible lap together,
                                                                with a view from above underneath
  uv run film.py pass POLICY.pt TRACK VIDEO.mp4 RIVAL START_M FROM_S TO_S   racing another car (RIVAL as in think.py, starting at START_M)
  uv run film.py line POLICY.pt TRACK PICTURE.png               the racing line from above, coloured by speed

The driving comes from the 2D model in car.py; MuJoCo only draws it. On a machine with no screen it needs EGL
(Ubuntu: sudo apt install libegl1 libegl-mesa0).
"""

import os, subprocess, sys

if sys.platform == "linux" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
import imageio_ffmpeg, numpy as np
from PIL import Image, ImageDraw, ImageFont
import car
from best import OUT
from drive import DT, laps, load
from track import Track

W, H = 1280, 720


def drive_lap(policy, name):
    if policy == "LQR":
        from compare import Lqr

        drive = Lqr([name])
    else:
        pol = load(policy)
        drive = lambda c: c.act(pol.steer(c.see()))
    (t,), (p,) = laps(drive, [name], trace=True)
    if t is None:
        raise SystemExit(f"{policy} leaves the track at {name}, so there's no lap to show")
    return t, p  # columns: time, s, vx, vy, r, n, mu, delta, pedal


def ghost(track):
    """The fastest possible lap, as (s, n, mu, delta) against time."""
    d = np.load(OUT / f"{track.name}.npz")
    k = track.at(d["s"], "kappa")
    ds = (d["vx"] * np.cos(d["mu"]) - d["vy"] * np.sin(d["mu"])) / (1 - d["n"] * k)
    h = track.length / len(ds)
    t = np.concatenate([[0], np.cumsum(h * (1 / ds + 1 / np.roll(ds, -1)) / 2)])
    wrap = lambda a: np.append(a, a[0])
    return lambda now: (
        np.interp(now % t[-1], t, np.append(d["s"], track.length)),
        *(np.interp(now % t[-1], t, wrap(d[f])) for f in ("n", "mu", "delta")),
    )


def ribbon(track, name, inner, outer, z, colour):
    """A strip of road between two offsets from the centre line, as a mesh."""
    a, b = track.place(track.s, inner), track.place(track.s, outer)
    n = len(a)
    i = np.arange(n)
    j = (i + 1) % n
    v = np.column_stack([np.vstack([a, b]), np.full(2 * n, z)])
    f = np.vstack([np.stack([i, i + n, j], 1), np.stack([j, i + n, j + n], 1)])
    f = np.vstack([f, f[:, ::-1]])  # visible from both sides
    s = lambda x, d: " ".join(f"{y:.{d}f}" for y in x.ravel())
    return (
        f'<mesh name="{name}" inertia="shell" vertex="{s(v, 3)}" face="{s(f, 0)}"/>',
        f'<geom type="mesh" mesh="{name}" rgba="{colour}" contype="0" conaffinity="0"/>',
    )


def body(name, paint, trim, alpha):
    """A generic closed-wheel race car out of simple shapes, 4.5 m long. x forwards, origin at the centre of mass."""
    box = lambda p, s, c, e="0 0 0": (
        f'<geom type="box" pos="{p}" size="{s}" euler="{e}" rgba="{c} {alpha}" contype="0" conaffinity="0"/>'
    )
    ell = lambda p, s, c: (
        f'<geom type="ellipsoid" pos="{p}" size="{s}" rgba="{c} {alpha}" contype="0" conaffinity="0"/>'
    )
    out = [
        box("-.05 0 .42", "2.1 .82 .17", paint),
        box("1.55 0 .52", ".62 .74 .07", paint, "0 6 0"),
        box("-1.5 0 .62", ".6 .84 .09", paint),
        ell("-.25 0 .74", "1.15 .66 .42", ".08 .09 .11"),
        box("-.35 0 1.1", ".5 .4 .025", paint),
        box("2.15 0 .17", ".22 .98 .03", trim),
        box("-2.1 0 1.12", ".2 .92 .025", trim),
        box("-2.0 .5 .9", ".07 .02 .22", trim),
        box("-2.0 -.5 .9", ".07 .02 .22", trim),
        box("-2.16 .6 .58", ".03 .18 .05", ".9 .05 .05"),
        box("-2.16 -.6 .58", ".03 .18 .05", ".9 .05 .05"),
        box("-.05 0 .24", "1.2 .98 .06", trim),
    ]
    for x, y in ((car.FRONT, 0.84), (car.FRONT, -0.84), (-car.REAR, 0.84), (-car.REAR, -0.84)):
        wheel = "".join(
            f'<geom type="cylinder" size="{r} {w}" euler="90 0 0" rgba="{c} {alpha}" contype="0" conaffinity="0"/>'
            for r, w, c in ((0.34, 0.14, ".05 .05 .05"), (0.2, 0.15, ".6 .6 .62"))
        )
        tag = f'name="{name}{"L" if y > 0 else "R"}" ' if x > 0 else ""
        out.append(f'<body {tag}pos="{x} {y} .34">{wheel}</body>')
    return f'<body name="{name}" mocap="true">{"".join(out)}</body>'


def scene(track, three=False):
    r = [
        ribbon(track, "road", -track.right, track.left, 0.02, ".25 .26 .28 1"),
        ribbon(track, "lineL", track.left - 0.15, track.left, 0.06, ".95 .95 .95 1"),
        ribbon(track, "lineR", -track.right, -track.right + 0.15, 0.06, ".95 .95 .95 1"),
    ]
    kerb = [
        ribbon(track, f"kerb{k}", a, b, 0.05, ".8 .12 .1 1")
        for k, a, b in (
            ("L", track.left, track.left + np.where(np.abs(track.kappa) > 0.006, 0.9, 0.01)),
            ("R", -track.right - np.where(np.abs(track.kappa) > 0.006, 0.9, 0.01), -track.right),
        )
    ]
    r += kerb
    mid = track.xy.mean(0)
    return f'''<mujoco><compiler angle="degree"/><visual><global offwidth="{W}" offheight="{H}" fovy="55"/><map znear="0.0005" zfar="1.2" fogstart=".25" fogend="1.1"/>
      <quality shadowsize="4096"/><rgba haze=".75 .84 .92 1" fog=".75 .84 .92 1"/></visual><statistic extent="1500" center="{mid[0]} {mid[1]} 0"/>
      <asset><texture type="skybox" builtin="gradient" rgb1=".75 .84 .92" rgb2=".3 .5 .8" width="256" height="256"/>
      <texture name="g" type="2d" builtin="checker" rgb1=".30 .46 .22" rgb2=".33 .50 .25" width="256" height="256"/><material name="g" texture="g" texrepeat="250 250"/>{"".join(m for m, _ in r)}</asset>
      <worldbody><light directional="true" dir=".3 .4 -1" diffuse=".75 .75 .72" ambient=".35 .35 .35" castshadow="false"/>
      <geom type="plane" size="4000 4000 1" pos="{mid[0]} {mid[1]} -.05" material="g"/>{"".join(g for _, g in r)}
      {body("me", ".95 .45 .05", ".1 .1 .12", 1)}{body("ghost", ".3 .75 1", ".6 .85 1", 0.35)}{body("lqr", ".62 .25 .9", ".2 .1 .3", 0.75) if three else ""}</worldbody></mujoco>'''


class Overlay:
    """Speed, pedals, lap time, gap to the ghost, and a map."""

    def __init__(self, track, title):
        self.track, self.title = track, title
        self.font = lambda s: ImageFont.load_default(size=s)
        lo, hi = track.xy.min(0), track.xy.max(0)
        self.k = 190 / max(hi - lo)
        self.lo, self.hi = lo, hi
        self.at = lambda p: (W - 220 + (p[0] - lo[0]) * self.k, 25 + (hi[1] - p[1]) * self.k)

    def __call__(self, img, now, v, pedal, gap, me, other, third=None):
        im = Image.fromarray(img).convert("RGBA")
        top = Image.new("RGBA", im.size)
        d = ImageDraw.Draw(top)
        f = self.font
        d.line(
            [self.at(p) for p in self.track.xy[::8]] + [self.at(self.track.xy[0])],
            fill=(255, 255, 255, 230),
            width=4,
        )
        for p, c in ((other, (90, 190, 255, 255)), (third, (175, 95, 245, 255)), (me, (255, 130, 20, 255))):
            if p is None:
                continue
            x, y = self.at(p)
            d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=c, outline=(0, 0, 0, 255))
        d.rounded_rectangle([20, H - 120, 390, H - 20], 10, fill=(0, 0, 0, 150))
        d.text((40, H - 112), f"{v * 3.6:.0f}", font=f(60), fill="white")
        d.text((165, H - 72), "km/h", font=f(22), fill="white")
        for y, val, c, lab in (
            (H - 98, max(pedal, 0), (70, 210, 90, 255), "throttle"),
            (H - 62, max(-pedal, 0), (235, 60, 50, 255), "brake"),
        ):
            d.rectangle([240, y + 16, 370, y + 26], fill=(90, 90, 90, 255))
            d.rectangle([240, y + 16, 240 + 130 * val, y + 26], fill=c)
            d.text((240, y - 3), lab, font=f(15), fill="white")
        d.rounded_rectangle([20, 20, 390, 112], 10, fill=(0, 0, 0, 150))
        d.text((36, 26), self.title, font=f(20), fill="white")
        d.text((36, 50), f"{int(now // 60)}:{now % 60:05.2f}", font=f(34), fill="white")
        d.text(
            (170, 62),
            gap if isinstance(gap, str) else f"{gap:+.2f} s to the best",
            font=f(20),
            fill=(140, 210, 255, 255),
        )
        return np.asarray(Image.alpha_composite(im, top).convert("RGB"))


def lap(policy, name, video, start=0.0, stop=None):
    import mujoco

    track = Track(name)
    total, p = drive_lap(policy, name)
    L = track.length
    best = ghost(track)
    m = mujoco.MjModel.from_xml_string(scene(track))
    d = mujoco.MjData(m)
    ren = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    draw = Overlay(track, name)
    ff = subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(round(1 / DT)),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(video),
        ],
        stdin=subprocess.PIPE,
    )
    ids = {
        n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        for n in ("me", "ghost", "meL", "meR", "ghostL", "ghostR")
    }
    t0 = p[0, 0] - (p[0, 1] - L) / p[0, 2]
    when = np.append(p[:, 0] - t0, total)
    where = np.append(p[:, 1] - L, L)
    b_s = np.linspace(0, L, 2000)
    grid = np.linspace(0, float(np.load(OUT / f"{name}.npz")["lap"]) - 1e-6, 4000)
    b_t = np.interp(b_s, [best(g)[0] for g in grid], grid)
    aim = None

    def put(who, s, n, mu, delta):
        h = float(track.at(s, "heading")) + mu
        xy = track.place(s, n)
        i = m.body_mocapid[ids[who]]
        d.mocap_pos[i] = [*xy, 0]
        d.mocap_quat[i] = [np.cos(h / 2), 0, 0, np.sin(h / 2)]
        for side in "LR":
            m.body_quat[ids[who + side]] = [np.cos(delta / 2), 0, 0, np.sin(delta / 2)]
        return xy, h

    for row in p:
        now, s = row[0] - t0, row[1] - L
        if s < start or (stop and s > stop):
            continue
        me, h = put("me", s, row[5], row[6], row[7])
        other, _ = put("ghost", *best(now))
        mujoco.mj_forward(m, d)
        go = h + np.arctan2(row[3], row[2])  # look where the car is going, so slides show
        aim = go if aim is None else aim + 0.18 * ((go - aim + np.pi) % (2 * np.pi) - np.pi)
        cam.lookat[:] = [me[0] + 4 * np.cos(aim), me[1] + 4 * np.sin(aim), 0.9]
        cam.distance, cam.azimuth, cam.elevation = 11.5, np.degrees(aim), -13
        ren.update_scene(d, cam)
        ff.stdin.write(
            draw(ren.render(), now, row[2], row[8], now - np.interp(s, b_s, b_t), me, other).tobytes()
        )
    ff.stdin.close()
    ff.wait()
    print(f"{name}: {total:.2f} s, saved {video}")


COLOURS = {"Self-taught": (255, 130, 20), "LQR": (175, 95, 245), "Fastest possible": (90, 190, 255)}


class Above:
    """The view from above: the road round the cars with the path each one took, and how far behind each is over the lap."""

    tall, wide = 480, 860

    def __init__(self, track, cars, best_at):
        self.track, self.cars = track, cars
        self.font = lambda s: ImageFont.load_default(size=s)
        L = track.length
        self.view = None
        self.s = np.linspace(0, L, 700)
        self.late = {
            w: np.interp(self.s, c["s"], c["t"]) - best_at(self.s)
            for w, c in cars.items()
            if w != "Fastest possible"
        }
        self.top = np.ceil(max(g.max() for g in self.late.values()) + 0.2)
        self.left, self.right = track.place(track.s, track.left), track.place(track.s, -track.right)

    def __call__(self, now, where):
        big = 2
        w, h = self.wide * big, self.tall * big
        im = Image.new("RGB", (W * big, h), (44, 62, 40))
        d = ImageDraw.Draw(im)
        xy = np.array([p[0] for p in where.values()])
        want = np.array(
            [
                *(xy.min(0) + xy.max(0)) / 2,
                max(np.ptp(xy[:, 0]) + 70, (np.ptp(xy[:, 1]) + 50) * self.wide / self.tall, 130),
            ]
        )  # keep all three in sight
        self.view = want if self.view is None else self.view + 0.06 * (want - self.view)
        cx, cy, span = self.view
        k = w / span
        px = lambda p: [
            (float(x), float(y))
            for x, y in np.stack([(p[:, 0] - cx) * k + w / 2, h / 2 - (p[:, 1] - cy) * k], 1)
        ]
        near = np.flatnonzero(np.hypot(*(self.track.xy - [cx, cy]).T) < span * 0.75)
        parts = np.split(near, np.flatnonzero(np.diff(near) > 1) + 1)
        for i in parts:
            if len(i) < 2:
                continue
            i = np.append(i, (i[-1] + 1) % len(self.left))
            d.polygon(px(self.left[i]) + px(self.right[i])[::-1], fill=(66, 69, 74))
            for e in (self.left, self.right):
                d.line(px(e[i]), fill=(240, 240, 240), width=4)
        for who, c in self.cars.items():
            i = (c["t"] <= now) & (np.hypot(*(c["xy"] - [cx, cy]).T) < span * 0.8) & (c["t"] > now - 25)
            if i.sum() > 1:
                d.line(px(c["xy"][i]), fill=COLOURS[who], width=5)
        for who, (p, a) in reversed(where.items()):
            box = np.array([[2.6, 1.1], [2.6, -1.1], [-2.4, -1.1], [-2.4, 1.1]]) * max(1, 20 / k)
            u = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            d.polygon(px(p + box @ u), fill=COLOURS[who], outline=(0, 0, 0))
        d.rectangle([w, 0, W * big, h], fill=(24, 28, 32))
        f = lambda n: self.font(n * big)
        x0, x1, y0, y1 = w + 50 * big, (W - 24) * big, 150 * big, (self.tall - 46) * big
        d.text(
            (w + 24 * big, 14 * big),
            "Seconds behind the fastest possible lap",
            font=f(17),
            fill=(200, 205, 210),
        )
        L = self.track.length
        X, Y = (lambda s: x0 + (x1 - x0) * s / L), (lambda g: y1 - (y1 - y0) * max(g, 0) / self.top)
        for g in range(int(self.top) + 1):
            d.line([x0, Y(g), x1, Y(g)], fill=(60, 66, 72), width=2)
            d.text((x0 - 24 * big, Y(g) - 9 * big), str(g), font=f(15), fill=(150, 156, 162))
        d.text((x0, y1 + 12 * big), "start", font=f(14), fill=(150, 156, 162))
        d.text((x1, y1 + 12 * big), "finish", font=f(14), fill=(150, 156, 162), anchor="ra")
        for j, (who, late) in enumerate(self.late.items()):
            c = self.cars[who]
            at = np.interp(now, c["t"], c["s"])
            i = self.s <= at
            y = (46 + 44 * j) * big
            behind = np.interp(at, self.s, late)
            d.rectangle([w + 24 * big, y + 6 * big, w + 44 * big, y + 26 * big], fill=COLOURS[who])
            d.text((w + 56 * big, y), who, font=f(24), fill="white")
            d.text(
                (x1, y),
                f"{c['t'][-1]:.2f} s" if now >= c["t"][-1] else f"+{max(behind, 0):.2f} s",
                font=f(24),
                fill="white",
                anchor="ra",
            )
            if i.sum() > 1:
                d.line(
                    [(X(a), Y(b)) for a, b in zip(self.s[i], late[i])],
                    fill=COLOURS[who],
                    width=6,
                    joint="curve",
                )
        return np.asarray(im.resize((W, self.tall), Image.LANCZOS))


def race(policy, name, video, start=0.0, stop=None):
    """start and stop are in seconds."""
    import mujoco

    track = Track(name)
    L = track.length
    best = ghost(track)
    cars = {}
    for who, source in (("Self-taught", policy), ("LQR", "LQR")):
        total, p = drive_lap(source, name)
        t0 = p[0, 0] - (p[0, 1] - L) / p[0, 2]
        end = p[-1].copy()
        end[0], end[1] = t0 + total, 2 * L
        p = np.vstack([p, end]) if p[-1, 0] < end[0] else p
        cars[who] = {
            "t": p[:, 0] - t0,
            "s": p[:, 1] - L,
            "n": p[:, 5],
            "mu": p[:, 6],
            "delta": p[:, 7],
            "v": p[:, 2],
            "pedal": p[:, 8],
        }
    fast = float(np.load(OUT / f"{name}.npz")["lap"])
    g = np.linspace(0, fast - 1e-6, 3000)
    q = np.array([best(t) for t in g])
    cars["Fastest possible"] = {"t": g, "s": q[:, 0], "n": q[:, 1], "mu": q[:, 2], "delta": q[:, 3]}
    for c in cars.values():
        c["xy"] = track.place(c["s"], c["n"])
    best_at = lambda s: np.interp(s, q[:, 0], g)
    m = mujoco.MjModel.from_xml_string(scene(track, True))
    d = mujoco.MjData(m)
    ren = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    draw = Overlay(track, name)
    above = Above(track, cars, best_at)
    ids = {
        n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        for n in ("me", "ghost", "lqr", "meL", "meR", "ghostL", "ghostR", "lqrL", "lqrR")
    }
    ff = subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H + above.tall}",
            "-r",
            str(round(1 / DT)),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(video),
        ],
        stdin=subprocess.PIPE,
    )
    aim = None
    last = max(c["t"][-1] for c in cars.values())
    stop = stop or last + DT
    for now in np.arange(start, min(stop, last + DT), DT):
        where = {}
        get = lambda c, f: float(np.interp(now, c["t"], c[f]))
        for who, b in (("Self-taught", "me"), ("LQR", "lqr"), ("Fastest possible", "ghost")):
            c = cars[who]
            s, n, mu, delta = best(now) if b == "ghost" else (get(c, f) for f in ("s", "n", "mu", "delta"))
            s += 0 if b == "ghost" else max(0, now - c["t"][-1]) * c["v"][-1]
            h = float(track.at(s, "heading")) + mu
            xy = track.place(s, n)
            i = m.body_mocapid[ids[b]]
            d.mocap_pos[i] = [*xy, 0]
            d.mocap_quat[i] = [np.cos(h / 2), 0, 0, np.sin(h / 2)]
            where[who] = xy, h
            for side in "LR":
                m.body_quat[ids[b + side]] = [np.cos(delta / 2), 0, 0, np.sin(delta / 2)]
        me, h = where["Self-taught"]
        mujoco.mj_forward(m, d)
        aim = h if aim is None else aim + 0.18 * ((h - aim + np.pi) % (2 * np.pi) - np.pi)
        c = cars["Self-taught"]
        cam.lookat[:] = [me[0] + 4 * np.cos(aim), me[1] + 4 * np.sin(aim), 0.9]
        cam.distance, cam.azimuth, cam.elevation = 17, np.degrees(aim), -21
        ren.update_scene(d, cam)
        show = min(now, c["t"][-1])
        frame = np.vstack(
            [
                draw(
                    ren.render(),
                    show,
                    get(c, "v"),
                    get(c, "pedal"),
                    show - float(best_at(get(c, "s"))),
                    me,
                    where["Fastest possible"][0],
                    where["LQR"][0],
                ),
                above(now, where),
            ]
        )
        ff.stdin.write(frame.tobytes())
    if now > last - DT * 2:
        [ff.stdin.write(frame.tobytes()) for _ in range(75)]  # hold the result
    ff.stdin.close()
    ff.wait()
    print(f"{name}: " + ", ".join(f"{w} {c['t'][-1]:.2f} s" for w, c in cars.items()) + f", saved {video}")


class Gap(Above):
    """The view from above, with the distance between the two cars next to it."""

    def __call__(self, now, where):
        im = Image.fromarray(super().__call__(now, where))
        d = ImageDraw.Draw(im)
        f = self.font
        w = self.wide
        d.rectangle([w, 0, W, self.tall], fill=(24, 28, 32))
        a, b = (self.cars[c] for c in ("Self-taught", "LQR"))
        gap = a["s"] - b["s"]
        i = a["t"] <= now
        top = max(20, np.abs(gap).max() * 1.1)
        x0, x1, y0, y1 = w + 56, W - 24, 120, self.tall - 50
        X, Y = (
            (lambda t: x0 + (x1 - x0) * t / a["t"][-1]),
            (lambda g: (y0 + y1) / 2 - (y1 - y0) / 2 * g / top),
        )
        d.rectangle([w + 24, 20, w + 40, 36], fill=COLOURS["Self-taught"])
        d.text((w + 48, 15), "Self-taught, thinking ahead", font=f(18), fill="white")
        d.rectangle([w + 24, 48, w + 40, 64], fill=COLOURS["LQR"])
        d.text((w + 48, 43), self.other, font=f(18), fill="white")
        d.text((x0, 84), "Metres in front of the other car", font=f(16), fill=(200, 205, 210))
        d.line([x0, Y(0), x1, Y(0)], fill=(120, 126, 132), width=1)
        for g in (-20, 0, 20):
            d.text((x0 - 10, Y(g)), f"{g:+d}" if g else "0", font=f(14), fill=(150, 156, 162), anchor="rm")
        if i.sum() > 1:
            d.line(
                [(X(t), Y(g)) for t, g in zip(a["t"][i], gap[i])],
                fill=COLOURS["Self-taught"],
                width=3,
                joint="curve",
            )
        d.text((x0, y1 + 14), "0 s", font=f(14), fill=(150, 156, 162))
        d.text((x1, y1 + 14), f"{a['t'][-1]:.0f} s", font=f(14), fill=(150, 156, 162), anchor="ra")
        return np.asarray(im)


def overtake(policy, name, video, kind, start, begin, end):
    """Two cars on the track together. kind is the other car (see think.py), start is where it starts (m), begin and end are in seconds."""
    import torch

    torch.set_num_threads(1)
    import mujoco, think

    track = Track(name)
    rows = []
    hit = False
    other = {
        "weak": "Self-taught, 20% less power",
        "level": "The same driver",
        "self": "The same driver",
        "lqr": "LQR at full speed",
    }.get(kind, "Slower LQR car")
    for w in think.race(load(policy), name, kind, torch.tensor([start]), seconds=end):
        side, how, _ = think.MOVES[w.A.now[0]].tolist()
        gap = float(w.ahead)
        hit |= bool(w.touch | w.offa | w.offb)
        say = (
            "in front"
            if gap < -think.LENGTH
            else "alongside"
            if gap < think.LENGTH
            else "waiting behind"
            if how == think.HOLD and not side
            else f"{'lining up' if how else 'going'} {'left' if side > 0 else 'right'}"
            if side
            else "catching up"
            if gap > 15
            else "close behind"
        )
        if w.t >= begin:
            rows.append(
                [np.r_[w.t - begin, float(b.s), b.x[0].numpy(), float(b.pedal)] for b in (w.a, w.b)] + [say]
            )
    cars = {}
    for j, who in enumerate(("Self-taught", "LQR")):
        q = np.array([r[j] for r in rows])
        cars[who] = {
            "t": q[:, 0],
            "s": q[:, 1],
            "v": q[:, 2],
            "n": q[:, 5],
            "mu": q[:, 6],
            "delta": q[:, 7],
            "pedal": q[:, 8],
            "xy": track.place(q[:, 1], q[:, 5]),
        }
    m = mujoco.MjModel.from_xml_string(scene(track, True).replace(".62 .25 .9 0.75", ".62 .25 .9 1"))
    d = mujoco.MjData(m)
    ren = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    draw = Overlay(track, name)
    above = Gap(track, cars, lambda s: 0 * s)
    above.other = other
    aim = None
    for g in range(m.ngeom):
        if (
            m.geom_bodyid[g]
            and mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.body_rootid[m.geom_bodyid[g]]) == "ghost"
        ):
            m.geom_rgba[g, 3] = 0
        if (
            m.geom_bodyid[g]
            and mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.body_rootid[m.geom_bodyid[g]]) == "lqr"
        ):
            m.geom_rgba[g, 3] = 1
    ff = subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H + above.tall}",
            "-r",
            str(round(1 / DT)),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(video),
        ],
        stdin=subprocess.PIPE,
    )
    for i, row in enumerate(rows):
        where = {}
        for who, b in (("Self-taught", "me"), ("LQR", "lqr")):
            q = cars[who]
            h = float(track.at(q["s"][i], "heading")) + q["mu"][i]
            xy = q["xy"][i]
            k = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)]
            d.mocap_pos[k] = [*xy, 0]
            d.mocap_quat[k] = [np.cos(h / 2), 0, 0, np.sin(h / 2)]
            where[who] = xy, h
            for side in "LR":
                m.body_quat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b + side)] = [
                    np.cos(q["delta"][i] / 2),
                    0,
                    0,
                    np.sin(q["delta"][i] / 2),
                ]
        me, h = where["Self-taught"]
        mujoco.mj_forward(m, d)
        aim = h if aim is None else aim + 0.18 * ((h - aim + np.pi) % (2 * np.pi) - np.pi)
        q = cars["Self-taught"]
        cam.lookat[:] = [me[0] + 4 * np.cos(aim), me[1] + 4 * np.sin(aim), 0.9]
        cam.distance, cam.azimuth, cam.elevation = 17, np.degrees(aim), -21
        ren.update_scene(d, cam)
        ff.stdin.write(
            np.vstack(
                [
                    draw(
                        ren.render(), row[0][0], q["v"][i], q["pedal"][i], row[2], me, None, where["LQR"][0]
                    ),
                    above(row[0][0], where),
                ]
            ).tobytes()
        )
    ff.stdin.close()
    ff.wait()
    print(f"{name}: {'TOUCHED OR WENT OFF' if hit else 'clean'}, ends {-gap:+.0f} m in front, saved {video}")


def line(policy, name, file):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    track = Track(name)
    total, p = drive_lap(policy, name)
    d = np.load(OUT / f"{name}.npz")
    s = np.append(track.s, track.length)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.5), dpi=110)
    lanes = (
        (f"Learned: {total:.2f} s", p[:, 1] - track.length, p[:, 5], p[:, 2]),
        (f"Fastest possible: {float(d['lap']):.2f} s", d["s"], d["n"], d["vx"]),
    )
    top = max(l[3].max() for l in lanes) * 3.6
    for ax, (label, at, n, v) in zip(axes, lanes):
        for side, sign in (("left", 1), ("right", -1)):
            e = track.place(s, sign * track.at(s, side))
            ax.plot(*e.T, color="0.55", lw=0.7)
        q = track.place(at, n)
        lc = LineCollection(
            np.stack([q[:-1], q[1:]], 1), array=v[:-1] * 3.6, cmap="viridis", lw=2.2, clim=(50, top)
        )
        ax.add_collection(lc)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{name}. {label}")
    fig.colorbar(lc, ax=axes, shrink=0.6, label="km/h")
    fig.savefig(file, bbox_inches="tight")
    print(f"saved {file}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["lap"]:
        lap(a[1], a[2], a[3], *map(float, a[4:6]))
    elif a[:1] == ["race"]:
        race(a[1], a[2], a[3], *map(float, a[4:6]))
    elif a[:1] == ["pass"]:
        overtake(a[1], a[2], a[3], a[4], *map(float, a[5:8]))
    elif a[:1] == ["line"]:
        line(*a[1:4])
    else:
        print(__doc__)
