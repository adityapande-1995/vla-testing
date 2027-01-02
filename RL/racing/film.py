"""Watch a lap.

  uv run film.py lap  POLICY.pt TRACK VIDEO.mp4 [FROM_M TO_M]   3D chase view, racing the fastest possible lap as a ghost
  uv run film.py race POLICY.pt TRACK VIDEO.mp4                 the policy, the LQR driver and the fastest possible
                                                                lap together, with a view from above underneath
  uv run film.py pass POLICY.pt TRACK VIDEO.mp4 RIVAL START_M FROM_S TO_S
                                                                racing another car (RIVAL as in think.py), which
                                                                starts at START_M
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
    best = np.load(OUT / f"{track.name}.npz")
    kappa = track.at(best["s"], "kappa")
    speed = (best["vx"] * np.cos(best["mu"]) - best["vy"] * np.sin(best["mu"])) / (1 - best["n"] * kappa)
    spacing = track.length / len(speed)
    times = np.concatenate([[0], np.cumsum(spacing * (1 / speed + 1 / np.roll(speed, -1)) / 2)])
    wrap = lambda a: np.append(a, a[0])
    return lambda now: (
        np.interp(now % times[-1], times, np.append(best["s"], track.length)),
        *(np.interp(now % times[-1], times, wrap(best[f])) for f in ("n", "mu", "delta")),
    )


def recorder(video, height, crf):
    """An ffmpeg process that turns raw frames written to it into a video. A lower crf is sharper and
    bigger."""
    given = f"-f rawvideo -pix_fmt rgb24 -s {W}x{height} -r {round(1 / DT)} -i -".split()
    made = f"-c:v libx264 -crf {crf} -pix_fmt yuv420p -movflags +faststart".split()
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *given, *made, str(video)]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def turned(angle):
    """A turn about the vertical, as MuJoCo wants it (a quaternion)."""
    return [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]


def follow(cam, me, heading, aim, distance, elevation):
    """Put the camera behind the car, turning smoothly towards heading. Returns where it aims now."""
    aim = heading if aim is None else aim + 0.18 * ((heading - aim + np.pi) % (2 * np.pi) - np.pi)
    cam.lookat[:] = [me[0] + 4 * np.cos(aim), me[1] + 4 * np.sin(aim), 0.9]
    cam.distance, cam.azimuth, cam.elevation = distance, np.degrees(aim), elevation
    return aim


def ribbon(track, name, inner, outer, z, colour):
    """A strip of road between two offsets from the centre line, as a mesh."""
    edge_a, edge_b = track.place(track.s, inner), track.place(track.s, outer)
    count = len(edge_a)
    here = np.arange(count)
    following = (here + 1) % count
    corners = np.column_stack([np.vstack([edge_a, edge_b]), np.full(2 * count, z)])
    faces = np.vstack(
        [
            np.stack([here, here + count, following], 1),
            np.stack([following, here + count, following + count], 1),
        ]
    )
    faces = np.vstack([faces, faces[:, ::-1]])  # visible from both sides
    numbers = lambda x, d: " ".join(f"{y:.{d}f}" for y in x.ravel())
    return (
        f'<mesh name="{name}" inertia="shell" vertex="{numbers(corners, 3)}" face="{numbers(faces, 0)}"/>',
        f'<geom type="mesh" mesh="{name}" rgba="{colour}" contype="0" conaffinity="0"/>',
    )


def body(name, paint, trim, alpha):
    """A generic closed-wheel race car out of simple shapes, 4.5 m long. x forwards, origin at the centre of
    mass."""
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
            f'<geom type="cylinder" size="{r} {w}" euler="90 0 0" rgba="{c} {alpha}" '
            'contype="0" conaffinity="0"/>'
            for r, w, c in ((0.34, 0.14, ".05 .05 .05"), (0.2, 0.15, ".6 .6 .62"))
        )
        tag = f'name="{name}{"L" if y > 0 else "R"}" ' if x > 0 else ""
        out.append(f'<body {tag}pos="{x} {y} .34">{wheel}</body>')
    return f'<body name="{name}" mocap="true">{"".join(out)}</body>'


def scene(track, three=False):
    strips = [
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
    strips += kerb
    mid = track.xy.mean(0)
    sky = ".75 .84 .92"
    meshes, shapes = "".join(m for m, _ in strips), "".join(g for _, g in strips)
    cars = body("me", ".95 .45 .05", ".1 .1 .12", 1) + body("ghost", ".3 .75 1", ".6 .85 1", 0.35)
    if three:
        cars += body("lqr", ".62 .25 .9", ".2 .1 .3", 0.75)
    return f'''<mujoco><compiler angle="degree"/>
      <visual><global offwidth="{W}" offheight="{H}" fovy="55"/><quality shadowsize="4096"/>
        <map znear="0.0005" zfar="1.2" fogstart=".25" fogend="1.1"/><rgba haze="{sky} 1" fog="{sky} 1"/></visual>
      <statistic extent="1500" center="{mid[0]} {mid[1]} 0"/>
      <asset><texture type="skybox" builtin="gradient" rgb1="{sky}" rgb2=".3 .5 .8" width="256" height="256"/>
        <texture name="g" type="2d" builtin="checker" rgb1=".30 .46 .22" rgb2=".33 .50 .25" width="256" height="256"/>
        <material name="g" texture="g" texrepeat="250 250"/>{meshes}</asset>
      <worldbody>
        <light directional="true" dir=".3 .4 -1" diffuse=".75 .75 .72" ambient=".35 .35 .35" castshadow="false"/>
        <geom type="plane" size="4000 4000 1" pos="{mid[0]} {mid[1]} -.05" material="g"/>{shapes}{cars}
      </worldbody></mujoco>'''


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
        base = Image.fromarray(img).convert("RGBA")
        top = Image.new("RGBA", base.size)
        pen = ImageDraw.Draw(top)
        font = self.font
        pen.line(
            [self.at(p) for p in self.track.xy[::8]] + [self.at(self.track.xy[0])],
            fill=(255, 255, 255, 230),
            width=4,
        )
        for p, colour in (
            (other, (90, 190, 255, 255)),
            (third, (175, 95, 245, 255)),
            (me, (255, 130, 20, 255)),
        ):
            if p is None:
                continue
            x, y = self.at(p)
            pen.ellipse([x - 6, y - 6, x + 6, y + 6], fill=colour, outline=(0, 0, 0, 255))
        pen.rounded_rectangle([20, H - 120, 390, H - 20], 10, fill=(0, 0, 0, 150))
        pen.text((40, H - 112), f"{v * 3.6:.0f}", font=font(60), fill="white")
        pen.text((165, H - 72), "km/h", font=font(22), fill="white")
        for y, val, colour, lab in (
            (H - 98, max(pedal, 0), (70, 210, 90, 255), "throttle"),
            (H - 62, max(-pedal, 0), (235, 60, 50, 255), "brake"),
        ):
            pen.rectangle([240, y + 16, 370, y + 26], fill=(90, 90, 90, 255))
            pen.rectangle([240, y + 16, 240 + 130 * val, y + 26], fill=colour)
            pen.text((240, y - 3), lab, font=font(15), fill="white")
        pen.rounded_rectangle([20, 20, 390, 112], 10, fill=(0, 0, 0, 150))
        pen.text((36, 26), self.title, font=font(20), fill="white")
        pen.text((36, 50), f"{int(now // 60)}:{now % 60:05.2f}", font=font(34), fill="white")
        pen.text(
            (170, 62),
            gap if isinstance(gap, str) else f"{gap:+.2f} s to the best",
            font=font(20),
            fill=(140, 210, 255, 255),
        )
        return np.asarray(Image.alpha_composite(base, top).convert("RGB"))


def lap(policy, name, video, start=0.0, stop=None):
    import mujoco

    track = Track(name)
    total, path = drive_lap(policy, name)
    length = track.length
    best = ghost(track)
    model = mujoco.MjModel.from_xml_string(scene(track))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, H, W)
    cam = mujoco.MjvCamera()
    draw = Overlay(track, name)
    ffmpeg = recorder(video, H, 20)
    ids = {
        n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
        for n in ("me", "ghost", "meL", "meR", "ghostL", "ghostR")
    }
    t0 = path[0, 0] - (path[0, 1] - length) / path[0, 2]
    best_s = np.linspace(0, length, 2000)
    grid = np.linspace(0, float(np.load(OUT / f"{name}.npz")["lap"]) - 1e-6, 4000)
    best_t = np.interp(best_s, [best(g)[0] for g in grid], grid)
    aim = None

    def put(who, s, n, mu, delta):
        heading = float(track.at(s, "heading")) + mu
        xy = track.place(s, n)
        slot = model.body_mocapid[ids[who]]
        data.mocap_pos[slot] = [*xy, 0]
        data.mocap_quat[slot] = turned(heading)
        for side in "LR":
            model.body_quat[ids[who + side]] = turned(delta)
        return xy, heading

    for row in path:
        now, s = row[0] - t0, row[1] - length
        if s < start or (stop and s > stop):
            continue
        me, heading = put("me", s, row[5], row[6], row[7])
        other, _ = put("ghost", *best(now))
        mujoco.mj_forward(model, data)
        go = heading + np.arctan2(row[3], row[2])  # look where the car is going, so slides show
        aim = follow(cam, me, go, aim, 11.5, -13)
        renderer.update_scene(data, cam)
        ffmpeg.stdin.write(
            draw(
                renderer.render(), now, row[2], row[8], now - np.interp(s, best_s, best_t), me, other
            ).tobytes()
        )
    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(f"{name}: {total:.2f} s, saved {video}")


COLOURS = {"Self-taught": (255, 130, 20), "LQR": (175, 95, 245), "Fastest possible": (90, 190, 255)}


class Above:
    """The view from above: the road round the cars with the path each one took, and how far behind each is
    over the lap."""

    tall, wide = 480, 860

    def __init__(self, track, cars, best_at):
        self.track, self.cars = track, cars
        self.font = lambda s: ImageFont.load_default(size=s)
        length = track.length
        self.view = None
        self.s = np.linspace(0, length, 700)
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
        picture = Image.new("RGB", (W * big, h), (44, 62, 40))
        pen = ImageDraw.Draw(picture)
        xy = np.array([p[0] for p in where.values()])
        # keep all three in sight
        want = np.array(
            [
                *(xy.min(0) + xy.max(0)) / 2,
                max(np.ptp(xy[:, 0]) + 70, (np.ptp(xy[:, 1]) + 50) * self.wide / self.tall, 130),
            ]
        )
        self.view = want if self.view is None else self.view + 0.06 * (want - self.view)
        cx, cy, span = self.view
        zoom = w / span
        pixels = lambda p: [
            (float(x), float(y))
            for x, y in np.stack([(p[:, 0] - cx) * zoom + w / 2, h / 2 - (p[:, 1] - cy) * zoom], 1)
        ]
        near = np.flatnonzero(np.hypot(*(self.track.xy - [cx, cy]).T) < span * 0.75)
        parts = np.split(near, np.flatnonzero(np.diff(near) > 1) + 1)
        for i in parts:
            if len(i) < 2:
                continue
            i = np.append(i, (i[-1] + 1) % len(self.left))
            pen.polygon(pixels(self.left[i]) + pixels(self.right[i])[::-1], fill=(66, 69, 74))
            for e in (self.left, self.right):
                pen.line(pixels(e[i]), fill=(240, 240, 240), width=4)
        for who, c in self.cars.items():
            i = (c["t"] <= now) & (np.hypot(*(c["xy"] - [cx, cy]).T) < span * 0.8) & (c["t"] > now - 25)
            if i.sum() > 1:
                pen.line(pixels(c["xy"][i]), fill=COLOURS[who], width=5)
        for who, (p, a) in reversed(where.items()):
            box = np.array([[2.6, 1.1], [2.6, -1.1], [-2.4, -1.1], [-2.4, 1.1]]) * max(1, 20 / zoom)
            turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            pen.polygon(pixels(p + box @ turn), fill=COLOURS[who], outline=(0, 0, 0))
        pen.rectangle([w, 0, W * big, h], fill=(24, 28, 32))
        font = lambda n: self.font(n * big)
        x0, x1, y0, y1 = w + 50 * big, (W - 24) * big, 150 * big, (self.tall - 46) * big
        pen.text(
            (w + 24 * big, 14 * big),
            "Seconds behind the fastest possible lap",
            font=font(17),
            fill=(200, 205, 210),
        )
        length = self.track.length
        x_of, y_of = (
            (lambda s: x0 + (x1 - x0) * s / length),
            (lambda g: y1 - (y1 - y0) * max(g, 0) / self.top),
        )
        for g in range(int(self.top) + 1):
            pen.line([x0, y_of(g), x1, y_of(g)], fill=(60, 66, 72), width=2)
            pen.text((x0 - 24 * big, y_of(g) - 9 * big), str(g), font=font(15), fill=(150, 156, 162))
        pen.text((x0, y1 + 12 * big), "start", font=font(14), fill=(150, 156, 162))
        pen.text((x1, y1 + 12 * big), "finish", font=font(14), fill=(150, 156, 162), anchor="ra")
        for j, (who, late) in enumerate(self.late.items()):
            c = self.cars[who]
            at = np.interp(now, c["t"], c["s"])
            i = self.s <= at
            y = (46 + 44 * j) * big
            behind = np.interp(at, self.s, late)
            pen.rectangle([w + 24 * big, y + 6 * big, w + 44 * big, y + 26 * big], fill=COLOURS[who])
            pen.text((w + 56 * big, y), who, font=font(24), fill="white")
            pen.text(
                (x1, y),
                f"{c['t'][-1]:.2f} s" if now >= c["t"][-1] else f"+{max(behind, 0):.2f} s",
                font=font(24),
                fill="white",
                anchor="ra",
            )
            if i.sum() > 1:
                pen.line(
                    [(x_of(a), y_of(b)) for a, b in zip(self.s[i], late[i])],
                    fill=COLOURS[who],
                    width=6,
                    joint="curve",
                )
        return np.asarray(picture.resize((W, self.tall), Image.LANCZOS))


def race(policy, name, video, start=0.0, stop=None):
    """start and stop are in seconds."""
    import mujoco

    track = Track(name)
    length = track.length
    best = ghost(track)
    cars = {}
    for who, source in (("Self-taught", policy), ("LQR", "LQR")):
        total, path = drive_lap(source, name)
        t0 = path[0, 0] - (path[0, 1] - length) / path[0, 2]
        end = path[-1].copy()
        end[0], end[1] = t0 + total, 2 * length
        path = np.vstack([path, end]) if path[-1, 0] < end[0] else path
        cars[who] = {
            "t": path[:, 0] - t0,
            "s": path[:, 1] - length,
            "n": path[:, 5],
            "mu": path[:, 6],
            "delta": path[:, 7],
            "v": path[:, 2],
            "pedal": path[:, 8],
        }
    fast = float(np.load(OUT / f"{name}.npz")["lap"])
    best_times = np.linspace(0, fast - 1e-6, 3000)
    best_path = np.array([best(t) for t in best_times])
    cars["Fastest possible"] = {
        "t": best_times,
        "s": best_path[:, 0],
        "n": best_path[:, 1],
        "mu": best_path[:, 2],
        "delta": best_path[:, 3],
    }
    for one in cars.values():
        one["xy"] = track.place(one["s"], one["n"])
    best_at = lambda s: np.interp(s, best_path[:, 0], best_times)
    model = mujoco.MjModel.from_xml_string(scene(track, True))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, H, W)
    cam = mujoco.MjvCamera()
    draw = Overlay(track, name)
    above = Above(track, cars, best_at)
    ids = {
        n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
        for n in ("me", "ghost", "lqr", "meL", "meR", "ghostL", "ghostR", "lqrL", "lqrR")
    }
    ffmpeg = recorder(video, H + above.tall, 21)
    aim = None
    last = max(c["t"][-1] for c in cars.values())
    stop = stop or last + DT
    for now in np.arange(start, min(stop, last + DT), DT):
        where = {}
        get = lambda c, f: float(np.interp(now, c["t"], c[f]))
        for who, shape in (("Self-taught", "me"), ("LQR", "lqr"), ("Fastest possible", "ghost")):
            one = cars[who]
            s, n, mu, delta = (
                best(now) if shape == "ghost" else (get(one, f) for f in ("s", "n", "mu", "delta"))
            )
            s += 0 if shape == "ghost" else max(0, now - one["t"][-1]) * one["v"][-1]
            heading = float(track.at(s, "heading")) + mu
            xy = track.place(s, n)
            slot = model.body_mocapid[ids[shape]]
            data.mocap_pos[slot] = [*xy, 0]
            data.mocap_quat[slot] = turned(heading)
            where[who] = xy, heading
            for side in "LR":
                model.body_quat[ids[shape + side]] = turned(delta)
        me, heading = where["Self-taught"]
        mujoco.mj_forward(model, data)
        aim = follow(cam, me, heading, aim, 17, -21)
        one = cars["Self-taught"]
        renderer.update_scene(data, cam)
        show = min(now, one["t"][-1])
        late = show - float(best_at(get(one, "s")))
        others = where["Fastest possible"][0], where["LQR"][0]
        front = draw(renderer.render(), show, get(one, "v"), get(one, "pedal"), late, me, *others)
        frame = np.vstack([front, above(now, where)])
        ffmpeg.stdin.write(frame.tobytes())
    if now > last - DT * 2:
        for _ in range(75):  # hold the result
            ffmpeg.stdin.write(frame.tobytes())
    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(f"{name}: " + ", ".join(f"{w} {c['t'][-1]:.2f} s" for w, c in cars.items()) + f", saved {video}")


class Gap(Above):
    """The view from above, with the distance between the two cars next to it."""

    def __call__(self, now, where):
        picture = Image.fromarray(super().__call__(now, where))
        pen = ImageDraw.Draw(picture)
        font = self.font
        w = self.wide
        pen.rectangle([w, 0, W, self.tall], fill=(24, 28, 32))
        a, b = (self.cars[c] for c in ("Self-taught", "LQR"))
        gap = a["s"] - b["s"]
        i = a["t"] <= now
        top = max(20, np.abs(gap).max() * 1.1)
        x0, x1, y0, y1 = w + 56, W - 24, 120, self.tall - 50
        x_of, y_of = (
            (lambda t: x0 + (x1 - x0) * t / a["t"][-1]),
            (lambda g: (y0 + y1) / 2 - (y1 - y0) / 2 * g / top),
        )
        pen.rectangle([w + 24, 20, w + 40, 36], fill=COLOURS["Self-taught"])
        pen.text((w + 48, 15), "Self-taught, thinking ahead", font=font(18), fill="white")
        pen.rectangle([w + 24, 48, w + 40, 64], fill=COLOURS["LQR"])
        pen.text((w + 48, 43), self.other, font=font(18), fill="white")
        pen.text((x0, 84), "Metres in front of the other car", font=font(16), fill=(200, 205, 210))
        pen.line([x0, y_of(0), x1, y_of(0)], fill=(120, 126, 132), width=1)
        for g in (-20, 0, 20):
            pen.text(
                (x0 - 10, y_of(g)), f"{g:+d}" if g else "0", font=font(14), fill=(150, 156, 162), anchor="rm"
            )
        if i.sum() > 1:
            pen.line(
                [(x_of(t), y_of(g)) for t, g in zip(a["t"][i], gap[i])],
                fill=COLOURS["Self-taught"],
                width=3,
                joint="curve",
            )
        pen.text((x0, y1 + 14), "0 s", font=font(14), fill=(150, 156, 162))
        pen.text((x1, y1 + 14), f"{a['t'][-1]:.0f} s", font=font(14), fill=(150, 156, 162), anchor="ra")
        return np.asarray(picture)


def overtake(policy, name, video, kind, start, begin, end):
    """Two cars on the track together. kind is the other car (see think.py), start is where it starts (m),
    begin and end are in seconds."""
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
    for moment in think.race(load(policy), name, kind, torch.tensor([start]), seconds=end):
        side, how, _ = think.MOVES[moment.A.now[0]].tolist()
        gap = float(moment.ahead)
        hit |= bool(moment.touch | moment.offa | moment.offb)
        if gap < -think.LENGTH:
            say = "in front"
        elif gap < think.LENGTH:
            say = "alongside"
        elif how == think.HOLD and not side:
            say = "waiting behind"
        elif side:
            say = f"{'lining up' if how else 'going'} {'left' if side > 0 else 'right'}"
        else:
            say = "catching up" if gap > 15 else "close behind"
        if moment.t >= begin:
            rows.append(
                [
                    np.r_[moment.t - begin, float(b.s), b.x[0].numpy(), float(b.pedal)]
                    for b in (moment.a, moment.b)
                ]
                + [say]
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
    model = mujoco.MjModel.from_xml_string(scene(track, True).replace(".62 .25 .9 0.75", ".62 .25 .9 1"))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, H, W)
    cam = mujoco.MjvCamera()
    draw = Overlay(track, name)
    above = Gap(track, cars, lambda s: 0 * s)
    above.other = other
    aim = None
    body_id = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
    for g in range(model.ngeom):  # no ghost here, and the other car is solid
        whole = model.body_rootid[model.geom_bodyid[g]]
        if whole == body_id("ghost"):
            model.geom_rgba[g, 3] = 0
        if whole == body_id("lqr"):
            model.geom_rgba[g, 3] = 1
    ffmpeg = recorder(video, H + above.tall, 21)
    for i, row in enumerate(rows):
        where = {}
        for who, shape in (("Self-taught", "me"), ("LQR", "lqr")):
            q = cars[who]
            heading = float(track.at(q["s"][i], "heading")) + q["mu"][i]
            xy = q["xy"][i]
            slot = model.body_mocapid[body_id(shape)]
            data.mocap_pos[slot] = [*xy, 0]
            data.mocap_quat[slot] = turned(heading)
            where[who] = xy, heading
            for side in "LR":
                model.body_quat[body_id(shape + side)] = turned(q["delta"][i])
        me, heading = where["Self-taught"]
        mujoco.mj_forward(model, data)
        aim = follow(cam, me, heading, aim, 17, -21)
        q = cars["Self-taught"]
        renderer.update_scene(data, cam)
        now = row[0][0]
        front = draw(renderer.render(), now, q["v"][i], q["pedal"][i], row[2], me, None, where["LQR"][0])
        ffmpeg.stdin.write(np.vstack([front, above(now, where)]).tobytes())
    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(f"{name}: {'TOUCHED OR WENT OFF' if hit else 'clean'}, ends {-gap:+.0f} m in front, saved {video}")


def line(policy, name, file):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    track = Track(name)
    total, path = drive_lap(policy, name)
    best = np.load(OUT / f"{name}.npz")
    places = np.append(track.s, track.length)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.5), dpi=110)
    lanes = (
        (f"Learned: {total:.2f} s", path[:, 1] - track.length, path[:, 5], path[:, 2]),
        (f"Fastest possible: {float(best['lap']):.2f} s", best["s"], best["n"], best["vx"]),
    )
    top = max(l[3].max() for l in lanes) * 3.6
    for ax, (label, at, n, v) in zip(axes, lanes):
        for side, sign in (("left", 1), ("right", -1)):
            edge = track.place(places, sign * track.at(places, side))
            ax.plot(*edge.T, color="0.55", lw=0.7)
        points = track.place(at, n)
        coloured = LineCollection(
            np.stack([points[:-1], points[1:]], 1), array=v[:-1] * 3.6, cmap="viridis", lw=2.2, clim=(50, top)
        )
        ax.add_collection(coloured)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{name}. {label}")
    fig.colorbar(coloured, ax=axes, shrink=0.6, label="km/h")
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
