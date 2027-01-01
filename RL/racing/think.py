"""Passing by thinking ahead: a few times a second, imagine each of a handful of moves for the next few seconds and take the best.

  uv run think.py POLICY.pt [TRACK ...]      start behind slower LQR cars, as in duel.py: how often does it get past?

The driving itself is done by a driver that only ever learnt to lap alone. To send it past on one side, it is shown a narrower road,
with the other car's part of it missing. To make it wait, its pedal is held back. It imagines the other car with the other car's
own controller, so it knows what that car will do.
"""
import sys
import torch
import duel                                                    # first: it sets how torch handles tiny numbers
import car
from drive import DT, EDGES, AHEAD, Road, load
from track import TEST

FULL, LIFT, HOLD = 0, 1, 2
MOVES = torch.tensor([(0, FULL, 0), (1, FULL, 0), (-1, FULL, 0), (1, LIFT, 0), (-1, LIFT, 0), (1, HOLD, 7), (-1, HOLD, 7), (0, HOLD, 8), (0, HOLD, 14), (0, HOLD, 24)])
                                                               # side to go (+1 left, 0 ignore it, -1 right), what to do with the pedal, gap to keep (m)
LOOK, EVERY = 4., 5                                            # seconds imagined; decisions between thinking again
SPACE, TIGHT = .6, .3                                          # m: room the narrower road leaves next to the other car; closer than this is risky
I, J = 10+len(AHEAD), len(EDGES)                               # where the road's edges are among the driver's inputs

class Thinker:
    def __init__(self, pol, road, names, n, **kw):
        self.pol, self.m = pol, len(MOVES); self.sim = duel.Duel(road, names, n*self.m, **kw); self.sim.test = True
        self.now = torch.zeros(n, dtype=torch.long); self.t = 0

    def steer(self, c, move):
        """What the driver does when told to make these moves."""
        side, how, gap = MOVES[move].unbind(1); o = c.see()[:,:I+2*J].clone(); half = car.WIDTH/2; b = c.other
        v, w = c.x[:,0], b.x[:,0]; near = (c.ahead.abs() < 70) & ~c.alone
        s = c.s[:,None]+EDGES; apart = (c.ahead[:,None]+EDGES*(w/v)[:,None]-EDGES).abs()           # how far apart the two will be when it gets there
        there = ((16-apart)/8).clamp(0, 1)*(near & (side != 0))[:,None]
        who = torch.arange(c.n)[:,None].expand(s.shape).reshape(-1); line = c.plan(who, s.reshape(-1))[:,3].view(s.shape)
        line = line+(b.x[:,3]-c.plan(who[::J], b.s)[:,3])[:,None]*(-EDGES/30).exp()             # where the other car will be across the road
        l, r = c.road.at(c.k, s, c.road.left, c.road.right); keep = l+r-2.7                          # never leave less than a car's width and a bit
        cut = lambda edge, z: torch.minimum((edge-z).clamp(min=0), keep)*there
        r = r-torch.where(side[:,None] > 0, cut(r, -(line+half+SPACE)), 0.); l = l-torch.where(side[:,None] < 0, cut(l, line-half-SPACE), 0.)
        o[:,6], o[:,7] = (l[:,0]-half-c.x[:,3])/4-1, (r[:,0]-half+c.x[:,3])/4-1; o[:,I:I+J], o[:,I+J:] = l/4-1.5, r/4-1.5
        a = self.pol.steer(o).clamp(-1, 1); p = a[:,1]; behind = near & (c.ahead > 0)
        p = torch.where(behind & (how == LIFT), torch.minimum(p, torch.full_like(p, -.1)), p)
        p = torch.where(behind & (how == HOLD), torch.minimum(p, ((w+(c.ahead-gap)/1.5-v)*.3).clamp(-1, 1)), p)
        return torch.stack([a[:,0], p], 1)

    def imagine(self, c):
        """Try every move for every car. Returns a score for each: metres gained, less a lot for a touch or leaving the road."""
        z, m = self.sim, self.m; rep = lambda x: x.repeat_interleave(m, 0)
        for a, b in ((z, c), (z.other, c.other)):
            for f in ("x", "s", "k", "pedal", "feel", "age", "grip"): setattr(a, f, rep(getattr(b, f)))
        z.other.power, z.pace, z.go, z.alone = rep(c.other.power), rep(c.pace), rep(c.go), rep(c.alone); z.look()
        move = torch.arange(m).repeat(c.n); bad = torch.full((z.n,), 1e3); tight = torch.zeros(z.n); s0 = z.s.clone(); end = z.s; T = int(LOOK/DT)
        for t in range(T):
            _, off = z.act(self.steer(z, move)); bad = torch.where(off & (bad > t), float(t), bad); tight = torch.maximum(tight, TIGHT-z.sep)
        gain = (z.s-s0).clamp(-50, 500); return (gain-40*tight.clamp(0, TIGHT)-torch.where(bad < T, 1000-5*bad, 0.)).view(c.n, m)

    def __call__(self, c):
        if self.t % EVERY == 0:
            score = self.imagine(c); score[torch.arange(c.n), self.now] += .5; self.now = score.argmax(1)       # no dithering between equals
        self.t += 1; return self.steer(c, self.now)

if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: sys.exit(__doc__)
    for name in a[1:] or TEST: print(name); duel.report(lambda c: Thinker(load(a[0]), c.road, [name], c.n), [name])
