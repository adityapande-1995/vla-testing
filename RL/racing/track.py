"""Race tracks, from the centre lines and widths of real circuits.

  uv run track.py list                 the tracks, with length, width and tightest corner
  uv run track.py plot TRACK FILE.png  draw one

The layouts come from the TUM racetrack database (LGPL-3.0, github.com/TUMFTM/racetrack-database) and download on
first use. Each is smoothed into a closed spline, then sampled every metre along its centre line.
"""

import os, sys, time, urllib.request, zlib
from pathlib import Path
import numpy as np
from scipy.interpolate import splev, splprep

DB = "https://raw.githubusercontent.com/TUMFTM/racetrack-database/e59595d1f3573b30d1ded6a08984935b957688e0/tracks"
CACHE = Path(__file__).parent / "tracks"
ALL = [
    "Austin",
    "BrandsHatch",
    "Budapest",
    "Catalunya",
    "Hockenheim",
    "IMS",
    "Melbourne",
    "MexicoCity",
    "Montreal",
    "Monza",
    "MoscowRaceway",
    "Norisring",
    "Nuerburgring",
    "Oschersleben",
    "Sakhir",
    "SaoPaulo",
    "Sepang",
    "Shanghai",
    "Silverstone",
    "Sochi",
    "Spa",
    "Spielberg",
    "Suzuka",
    "YasMarina",
    "Zandvoort",
]
TEST = ["Monza", "Spa", "Suzuka", "Silverstone"]  # never practised on: kept for testing
TRAIN = [t for t in ALL if t not in TEST]
# practice tracks the copying driver holds back, to choose its best version
CHECK = ["BrandsHatch", "Catalunya", "Sepang"]
VERSIONS = 32  # bent copies of each practice track
DS = 1.0  # metres between samples


class Track:
    """A closed track. Arrays are per sample, every DS metres: position, heading, curvature (1/m, positive
    turning left) and the room to each side of the centre line (m). "Sepang_7" is Sepang bent out of shape,
    seventh version."""

    def __init__(self, name):
        self.name = name
        real, *version = name.split("_")
        saved = CACHE / "ready" / f"{name}.npz"
        if saved.exists():
            self.__dict__.update({k: v if v.ndim else float(v) for k, v in np.load(saved).items()})
            return
        raw = np.loadtxt(fetch(real), delimiter=",", comments="#")
        if version:
            raw = bend(raw, name)
        if np.hypot(*(raw[0, :2] - raw[-1, :2])) < 1:
            raw = raw[:-1]
        xy, right, left = raw[:, :2], raw[:, 2], raw[:, 3]
        direction = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
        direction /= np.hypot(*direction.T)[:, None]
        normal = np.stack([-direction[:, 1], direction[:, 0]], 1)
        edges = xy + normal * left[:, None], xy - normal * right[:, None]
        # Smooth the centre line only as much as needed: at a hairpin, its centre of curvature must stay well
        # outside
        # the track, or places along the inside edge would no longer have one distance along the lap.
        for smooth in 0.05 * 1.5 ** np.arange(20):
            self.line(xy, smooth)
            self.left, self.right = self.room(edges[0], 1), self.room(edges[1], -1)
            # the car is 2 m wide
            self.fold = min(
                (1 - (self.left - 1) * self.kappa).min(), (1 + (self.right - 1) * self.kappa).min()
            )
            if self.fold > 0.2:
                break
        else:
            raise ValueError(f"{name}: hairpin too tight for this track model")
        saved.parent.mkdir(parents=True, exist_ok=True)
        part = saved.with_name(f"{name}.{os.getpid()}.part.npz")
        np.savez(part, **{k: v for k, v in self.__dict__.items() if k != "name"})
        part.replace(saved)  # quicker next time

    def line(self, xy, smooth):
        closed = np.vstack([xy, xy[:1]])
        tck, _ = splprep(closed.T, s=smooth * len(closed), per=1)
        fine = np.linspace(0, 1, 20 * len(xy) + 1)
        speed = np.hypot(*splev(fine, tck, der=1))
        arc = np.concatenate([[0], np.cumsum((speed[1:] + speed[:-1]) / 2 * np.diff(fine))])
        self.length = arc[-1]
        n = int(round(self.length / DS))
        self.ds = self.length / n
        self.s = np.arange(n) * self.ds
        t = self.t = np.interp(self.s, arc, fine)
        (x, y), (dx, dy), (ddx, ddy) = splev(t, tck), splev(t, tck, der=1), splev(t, tck, der=2)
        self.xy = np.stack([x, y], 1)
        self.heading = np.unwrap(np.arctan2(dy, dx))
        self.kappa = (dx * ddy - dy * ddx) / np.hypot(dx, dy) ** 3

    def room(self, edge, side):
        """Distance from the centre line to an edge of the real track, measured square to the line."""
        following = np.roll(edge, -1, 0)
        part = np.linspace(0, 1, 8, endpoint=False)[:, None, None]
        # a point about every 0.6 m
        points = (edge * (1 - part) + following * part).transpose(1, 0, 2).reshape(-1, 2)
        # those within about 60 m
        near = (np.round(self.t * len(points)).astype(int)[:, None] + np.arange(-100, 101)) % len(points)
        offset = points[near] - self.xy[:, None]
        cos, sin = np.cos(self.heading)[:, None], np.sin(self.heading)[:, None]
        along, across = (
            offset[..., 0] * cos + offset[..., 1] * sin,
            side * (offset[..., 1] * cos - offset[..., 0] * sin),
        )
        out = np.where((np.abs(along) < 1) & (across > 0), across, 99).min(1)  # nearest edge straight across
        bad = out > 40
        out[bad] = np.interp(self.s[bad], self.s[~bad], out[~bad], period=self.length)
        return out

    def at(self, s, field):
        """A field at distances s along the centre line, interpolated, wrapping round the lap."""
        values = getattr(self, field)
        position = np.asarray(s, float) / self.ds
        before = np.floor(position).astype(int)
        part = position - before
        step = values[(before + 1) % len(values)] - values[before % len(values)]
        if field == "heading":
            step = (step + np.pi) % (2 * np.pi) - np.pi  # the join: headings differ by a full turn
        return values[before % len(values)] + part * step

    def place(self, s, n):
        """World position of a point n metres to the left of the centre line, at distance s."""
        s = np.asarray(s, float)
        heading = self.at(s, "heading")
        centre = np.stack([np.interp(s, self.s, c, period=self.length) for c in self.xy.T], -1)
        return centre + np.stack([-np.sin(heading), np.cos(heading)], -1) * np.asarray(n, float)[..., None]


def bend(raw, name):
    """Stretch a track differently in two directions, then push it about in smooth waves: new corners, same
    character."""
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    xy = raw[:, :2] - raw[:, :2].mean(0)
    turn = rng.uniform(0, np.pi)
    cos, sin = np.cos(turn), np.sin(turn)
    xy = xy @ np.array([[cos, -sin], [sin, cos]]) * rng.uniform(0.75, 1.35, 2)
    for wave in (1500, 800, 400):  # metres; shorter waves push less, so nothing kinks
        for _ in range(2):
            way, push = rng.uniform(0, 2 * np.pi, 2)
            wave_number = 2 * np.pi / wave
            xy = xy + 0.35 / wave_number * rng.uniform(0.3, 1) * np.sin(
                wave_number * (xy @ [np.cos(way), np.sin(way)]) + rng.uniform(0, 2 * np.pi)
            )[:, None] * [np.cos(push), np.sin(push)]
    return np.hstack([xy, raw[:, 2:] * rng.uniform(0.85, 1.2)])


def versions(name, count):
    """Bent versions of a track to practise on, leaving out any with a corner too tight to be real."""
    file, out = CACHE / "ready" / f"{name}.{count}.txt", []
    if file.exists():
        return file.read_text().split()
    for i in range(count):
        try:
            # real circuits have nothing much under 10 m
            tight = np.abs(Track(f"{name}_{i}").kappa).max() > 1 / 8
        except ValueError:
            continue
        if not tight:
            out.append(f"{name}_{i}")
    file.write_text(" ".join(out))
    return out


def fetch(name):
    path = CACHE / f"{name}.csv"
    for attempt in range(6):
        if path.exists():
            return path
        try:
            data = urllib.request.urlopen(f"{DB}/{name}.csv", timeout=8).read()
            CACHE.mkdir(exist_ok=True)
            part = path.with_suffix(".part")
            part.write_bytes(data)
            part.replace(path)
        except OSError as e:
            if attempt == 5:
                raise SystemExit(f"Could not download {name}: {e}")
            time.sleep(1)
    return path


def plot(track, file, lines=(), title=None):
    """Draw the track, and optionally racing lines: (s, n, speed m/s, label) each."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    fig, ax = plt.subplots(figsize=(8, 8), dpi=120)
    s = np.append(track.s, track.length)
    for side, sign in (("left", 1), ("right", -1)):
        edge = track.place(s, sign * track.at(s, side))
        ax.plot(edge[:, 0], edge[:, 1], color="0.3", lw=0.8)
    for s_, n_, speed, label in lines:
        path = track.place(s_, n_)
        segments = np.stack([path[:-1], path[1:]], 1)
        coloured = LineCollection(segments, array=speed[:-1] * 3.6, cmap="viridis", lw=1.6)
        ax.add_collection(coloured)
        fig.colorbar(coloured, ax=ax, shrink=0.6, label=f"{label} speed (km/h)")
    ax.plot(*track.place(np.zeros(1), np.array([0.0]))[0], "r|", ms=14, mew=2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title or f"{track.name}: {track.length / 1000:.2f} km")
    fig.savefig(file, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:2] == ["list"]:
        for name in ALL:
            t = Track(name)
            w = t.left + t.right
            print(
                f"{name:14s} {'test ' if name in TEST else 'train'} {t.length:7.0f} m  "
                f"width {w.min():4.1f}-{w.max():4.1f} m  "
                f"tightest corner {1 / np.abs(t.kappa).max():5.1f} m radius"
            )
    elif sys.argv[1:2] == ["plot"]:
        plot(Track(sys.argv[2]), sys.argv[3])
    else:
        print(__doc__)
