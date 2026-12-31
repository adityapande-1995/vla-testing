"""Watch a lap.

  uv run film.py lap  POLICY.pt TRACK VIDEO.mp4 [FROM_M TO_M]   3D chase view, racing the fastest possible lap as a ghost
  uv run film.py line POLICY.pt TRACK PICTURE.png               the racing line from above, coloured by speed

The driving comes from the 2D model in car.py; MuJoCo only draws it. On a machine with no screen it needs EGL
(Ubuntu: sudo apt install libegl1 libegl-mesa0).
"""
import os, subprocess, sys
if sys.platform == "linux" and not os.environ.get("DISPLAY"): os.environ.setdefault("MUJOCO_GL", "egl")
import imageio_ffmpeg, numpy as np
from PIL import Image, ImageDraw, ImageFont
import car
from best import OUT
from drive import DT, laps, load
from track import Track

W, H = 1280, 720

def drive_lap(policy, name):
    pol = load(policy); (t,), (p,) = laps(lambda c: c.act(pol.steer(c.see())), [name], trace=True)
    if t is None: raise SystemExit(f"The policy leaves the track at {name}, so there's no lap to show")
    return t, p                                               # columns: time, s, vx, vy, r, n, mu, delta, pedal

def ghost(track):
    """The fastest possible lap, as (s, n, mu, delta) against time."""
    d = np.load(OUT/f"{track.name}.npz"); k = track.at(d["s"], "kappa")
    ds = (d["vx"]*np.cos(d["mu"])-d["vy"]*np.sin(d["mu"]))/(1-d["n"]*k); h = track.length/len(ds)
    t = np.concatenate([[0], np.cumsum(h*(1/ds+1/np.roll(ds, -1))/2)]); wrap = lambda a: np.append(a, a[0])
    return lambda now: (np.interp(now % t[-1], t, np.append(d["s"], track.length)), *(np.interp(now % t[-1], t, wrap(d[f])) for f in ("n", "mu", "delta")))

def ribbon(track, name, inner, outer, z, colour):
    """A strip of road between two offsets from the centre line, as a mesh."""
    a, b = track.place(track.s, inner), track.place(track.s, outer); n = len(a); i = np.arange(n); j = (i+1) % n
    v = np.column_stack([np.vstack([a, b]), np.full(2*n, z)]); f = np.vstack([np.stack([i, i+n, j], 1), np.stack([j, i+n, j+n], 1)])
    f = np.vstack([f, f[:,::-1]])                             # visible from both sides
    s = lambda x, d: " ".join(f"{y:.{d}f}" for y in x.ravel())
    return (f'<mesh name="{name}" inertia="shell" vertex="{s(v, 3)}" face="{s(f, 0)}"/>',
            f'<geom type="mesh" mesh="{name}" rgba="{colour}" contype="0" conaffinity="0"/>')

def body(name, paint, trim, alpha):
    """A generic closed-wheel race car out of simple shapes, 4.5 m long. x forwards, origin at the centre of mass."""
    box = lambda p, s, c, e="0 0 0": f'<geom type="box" pos="{p}" size="{s}" euler="{e}" rgba="{c} {alpha}" contype="0" conaffinity="0"/>'
    ell = lambda p, s, c: f'<geom type="ellipsoid" pos="{p}" size="{s}" rgba="{c} {alpha}" contype="0" conaffinity="0"/>'
    out = [box("-.05 0 .42", "2.1 .82 .17", paint), box("1.55 0 .52", ".62 .74 .07", paint, "0 6 0"), box("-1.5 0 .62", ".6 .84 .09", paint),
           ell("-.25 0 .74", "1.15 .66 .42", ".08 .09 .11"), box("-.35 0 1.1", ".5 .4 .025", paint), box("2.15 0 .17", ".22 .98 .03", trim),
           box("-2.1 0 1.12", ".2 .92 .025", trim), box("-2.0 .5 .9", ".07 .02 .22", trim), box("-2.0 -.5 .9", ".07 .02 .22", trim),
           box("-2.16 .6 .58", ".03 .18 .05", ".9 .05 .05"), box("-2.16 -.6 .58", ".03 .18 .05", ".9 .05 .05"), box("-.05 0 .24", "1.2 .98 .06", trim)]
    for x, y in ((car.FRONT, .84), (car.FRONT, -.84), (-car.REAR, .84), (-car.REAR, -.84)):
        wheel = "".join(f'<geom type="cylinder" size="{r} {w}" euler="90 0 0" rgba="{c} {alpha}" contype="0" conaffinity="0"/>' for r, w, c in ((.34, .14, ".05 .05 .05"), (.2, .15, ".6 .6 .62")))
        tag = f'name="{name}{"L" if y > 0 else "R"}" ' if x > 0 else ""
        out.append(f'<body {tag}pos="{x} {y} .34">{wheel}</body>')
    return f'<body name="{name}" mocap="true">{"".join(out)}</body>'

def scene(track):
    r = [ribbon(track, "road", -track.right, track.left, .02, ".25 .26 .28 1"),
         ribbon(track, "lineL", track.left-.15, track.left, .06, ".95 .95 .95 1"), ribbon(track, "lineR", -track.right, -track.right+.15, .06, ".95 .95 .95 1")]
    kerb = [ribbon(track, f"kerb{k}", a, b, .05, ".8 .12 .1 1") for k, a, b in (("L", track.left, track.left+np.where(np.abs(track.kappa) > .006, .9, .01)),
                                                                               ("R", -track.right-np.where(np.abs(track.kappa) > .006, .9, .01), -track.right))]
    r += kerb; mid = track.xy.mean(0)
    return f'''<mujoco><compiler angle="degree"/><visual><global offwidth="{W}" offheight="{H}" fovy="55"/><map znear="0.0005" zfar="1.2" fogstart=".25" fogend="1.1"/>
      <quality shadowsize="4096"/><rgba haze=".75 .84 .92 1" fog=".75 .84 .92 1"/></visual><statistic extent="1500" center="{mid[0]} {mid[1]} 0"/>
      <asset><texture type="skybox" builtin="gradient" rgb1=".75 .84 .92" rgb2=".3 .5 .8" width="256" height="256"/>
      <texture name="g" type="2d" builtin="checker" rgb1=".30 .46 .22" rgb2=".33 .50 .25" width="256" height="256"/><material name="g" texture="g" texrepeat="250 250"/>{"".join(m for m, _ in r)}</asset>
      <worldbody><light directional="true" dir=".3 .4 -1" diffuse=".75 .75 .72" ambient=".35 .35 .35" castshadow="false"/>
      <geom type="plane" size="4000 4000 1" pos="{mid[0]} {mid[1]} -.05" material="g"/>{"".join(g for _, g in r)}
      {body("me", ".95 .45 .05", ".1 .1 .12", 1)}{body("ghost", ".3 .75 1", ".6 .85 1", .35)}</worldbody></mujoco>'''

class Overlay:
    """Speed, pedals, lap time, gap to the ghost, and a map."""
    def __init__(self, track, title):
        self.track, self.title = track, title; self.font = lambda s: ImageFont.load_default(size=s)
        lo, hi = track.xy.min(0), track.xy.max(0); self.k = 190/max(hi-lo); self.lo, self.hi = lo, hi
        self.at = lambda p: (W-220+(p[0]-lo[0])*self.k, 25+(hi[1]-p[1])*self.k)
    def __call__(self, img, now, v, pedal, gap, me, other):
        im = Image.fromarray(img).convert("RGBA"); top = Image.new("RGBA", im.size); d = ImageDraw.Draw(top); f = self.font
        d.line([self.at(p) for p in self.track.xy[::8]]+[self.at(self.track.xy[0])], fill=(255,255,255,230), width=4)
        for p, c in ((other, (90,190,255,255)), (me, (255,130,20,255))): x, y = self.at(p); d.ellipse([x-6, y-6, x+6, y+6], fill=c, outline=(0,0,0,255))
        d.rounded_rectangle([20, H-120, 390, H-20], 10, fill=(0,0,0,150)); d.text((40, H-112), f"{v*3.6:.0f}", font=f(60), fill="white"); d.text((165, H-72), "km/h", font=f(22), fill="white")
        for y, val, c, lab in ((H-98, max(pedal, 0), (70,210,90,255), "throttle"), (H-62, max(-pedal, 0), (235,60,50,255), "brake")):
            d.rectangle([240, y+16, 370, y+26], fill=(90,90,90,255)); d.rectangle([240, y+16, 240+130*val, y+26], fill=c); d.text((240, y-3), lab, font=f(15), fill="white")
        d.rounded_rectangle([20, 20, 390, 112], 10, fill=(0,0,0,150)); d.text((36, 26), self.title, font=f(20), fill="white"); d.text((36, 50), f"{int(now//60)}:{now%60:05.2f}", font=f(34), fill="white")
        d.text((170, 62), f"{gap:+.2f} s to the best", font=f(20), fill=(140,210,255,255))
        return np.asarray(Image.alpha_composite(im, top).convert("RGB"))

def lap(policy, name, video, start=0., stop=None):
    import mujoco
    track = Track(name); total, p = drive_lap(policy, name); L = track.length; best = ghost(track)
    m = mujoco.MjModel.from_xml_string(scene(track)); d = mujoco.MjData(m); ren = mujoco.Renderer(m, H, W); cam = mujoco.MjvCamera(); draw = Overlay(track, name)
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(round(1/DT)), "-i", "-",
                           "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)], stdin=subprocess.PIPE)
    ids = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("me", "ghost", "meL", "meR", "ghostL", "ghostR")}
    t0 = p[0,0]-(p[0,1]-L)/p[0,2]; when = np.append(p[:,0]-t0, total); where = np.append(p[:,1]-L, L); b_s = np.linspace(0, L, 2000)
    grid = np.linspace(0, float(np.load(OUT/f"{name}.npz")["lap"])-1e-6, 4000); b_t = np.interp(b_s, [best(g)[0] for g in grid], grid); aim = None
    def put(who, s, n, mu, delta):
        h = float(track.at(s, "heading"))+mu; xy = track.place(s, n); i = m.body_mocapid[ids[who]]
        d.mocap_pos[i] = [*xy, 0]; d.mocap_quat[i] = [np.cos(h/2), 0, 0, np.sin(h/2)]
        for side in "LR": m.body_quat[ids[who+side]] = [np.cos(delta/2), 0, 0, np.sin(delta/2)]
        return xy, h
    for row in p:
        now, s = row[0]-t0, row[1]-L
        if s < start or (stop and s > stop): continue
        me, h = put("me", s, row[5], row[6], row[7]); other, _ = put("ghost", *best(now)); mujoco.mj_forward(m, d)
        go = h+np.arctan2(row[3], row[2])                     # look where the car is going, so slides show
        aim = go if aim is None else aim+.18*((go-aim+np.pi) % (2*np.pi)-np.pi)
        cam.lookat[:] = [me[0]+4*np.cos(aim), me[1]+4*np.sin(aim), .9]; cam.distance, cam.azimuth, cam.elevation = 11.5, np.degrees(aim), -13
        ren.update_scene(d, cam); ff.stdin.write(draw(ren.render(), now, row[2], row[8], now-np.interp(s, b_s, b_t), me, other).tobytes())
    ff.stdin.close(); ff.wait(); print(f"{name}: {total:.2f} s, saved {video}")

def line(policy, name, file):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    track = Track(name); total, p = drive_lap(policy, name); d = np.load(OUT/f"{name}.npz"); s = np.append(track.s, track.length)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.5), dpi=110)
    lanes = ((f"Learned: {total:.2f} s", p[:,1]-track.length, p[:,5], p[:,2]), (f"Fastest possible: {float(d['lap']):.2f} s", d["s"], d["n"], d["vx"])); top = max(l[3].max() for l in lanes)*3.6
    for ax, (label, at, n, v) in zip(axes, lanes):
        for side, sign in (("left", 1), ("right", -1)): e = track.place(s, sign*track.at(s, side)); ax.plot(*e.T, color="0.55", lw=.7)
        q = track.place(at, n); lc = LineCollection(np.stack([q[:-1], q[1:]], 1), array=v[:-1]*3.6, cmap="viridis", lw=2.2, clim=(50, top)); ax.add_collection(lc)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(f"{name}. {label}")
    fig.colorbar(lc, ax=axes, shrink=.6, label="km/h"); fig.savefig(file, bbox_inches="tight"); print(f"saved {file}")

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["lap"]: lap(a[1], a[2], a[3], *map(float, a[4:6]))
    elif a[:1] == ["line"]: line(*a[1:4])
    else: print(__doc__)
