# Racing

Can a car teach itself to lap a real circuit as fast as possible, in simulation?

![An orange race car stays just ahead of a purple one round Suzuka, with a view from above and a graph of the gaps](docs/race.gif)

*Suzuka: the esses, the last chicane and the finish. **Orange** taught itself to drive. **Purple** is a classical controller
(LQR). **Pale blue** is the fastest possible lap, worked out by calculation. Orange finishes in
120.04 s and purple in 120.42 s. Each drives its own lap; they are drawn together to compare, and can't touch.*

After about an hour and 20 minutes of practice at a circuit, it's **quicker than a classical racing controller** at normal
grip, and 2.5% slower than the fastest possible lap. It never sees a racing line. At a circuit it has never seen, it's 7%
slower, and sometimes goes off.

## Results

Four circuits were kept back for testing. Times are for a flying lap at normal grip, with the gap to the fastest possible.

| | Self-taught, never been there | Self-taught, after practising there | LQR | Fastest possible |
|---|---|---|---|---|
| Monza | off the track | **107.55 s** (+2.2%) | 108.15 s (+2.8%) | 105.20 s |
| Spa | 144.80 s (+7.4%) | **138.65 s** (+2.8%) | 138.91 s (+3.0%) | 134.83 s |
| Suzuka | 125.58 s (+7.4%) | **120.04 s** (+2.7%) | 120.42 s (+3.0%) | 116.90 s |
| Silverstone | 122.92 s (+7.2%) | **117.48 s** (+2.4%) | 117.83 s (+2.7%) | 114.70 s |
| **Average** | 3 of 4 finished, +7.3% | 4 of 4, **+2.5%** | 4 of 4, +2.9% | |

On a slippery track the classical controller is still better. Here the gap is to the fastest possible lap at that grip:

| | Never been there | After practising there | LQR |
|---|---|---|---|
| 3% less grip | 2 of 4 finished, +7.3% | 4 of 4, +2.5% | **4 of 4, +1.9%** |
| 6% less grip | 1 of 4 finished | 0 of 4 | 0 of 4 |

- **LQR** is the classical approach: calculate a good lap first, then steer back towards it. It needs the car's equations
  and a new plan for each track, so it knows each circuit in advance too. That makes the "after practising" column the
  fair comparison.
- **The practised drivers are one per circuit.** Each started as the general driver and practised for about 80 minutes on
  two CPU cores, in two sessions (55 and 25). The settings were chosen on other tracks, but the best moment to stop was picked on the circuit itself.
- **A driver that copied the LQR first** and then improved by trial and error did worse: 2 of 4 finished, +9.0%, and none
  with 3% less grip.

![Monza from above, twice: the learned line and the fastest possible line, coloured by speed](docs/monza_line.png)

![The same stretch of Silverstone three times: early on, before practising there and after](docs/learning.gif)

*The same stretch of Silverstone, starting together: an early version (125.8 s lap), the general driver (122.9 s) and
the one that practised there (117.5 s).*

## How it works

- **The tracks** are 25 real circuits: 21 to practise on and 4 for testing. Practice also uses 270 bent copies, so
  there are always new corners.
- **The car** is a 2D model of a GT car: 1,300 kg, 380 kW, slick tyres that slide past their limit, and downforce. MuJoCo
  only draws the 3D video.
- **The policy** is a neural network with about 82,000 parameters. 25 times a second it sees the car's motion and
  the next 300 m of road, and picks a steering angle and pedal position.
- **The reward** is distance covered, minus points for going off or getting very close to a white line.
- **Learning starts with trial and error** (PPO), then switches to calculus. The simulator is made of smooth formulas, so
  PyTorch can work backwards through two seconds of driving and say how each input changed the distance
  ([short-horizon actor-critic](https://arxiv.org/abs/2204.07137)).
- **The fastest possible lap** comes from an optimiser (CasADi and IPOPT) using the same car. It's the best of
  several attempts, not a proven limit.

## What went wrong on the way

- **Trial and error got stuck at about 10% off.** Slowing down everywhere was the easiest way to stop crashing. Using the
  slope of the physics fixed that.
- **Copying didn't work.** The LQR is so close to the limit that tiny copying errors made the car slide, and it can't
  show how to recover from a slide. It also learned its practice tracks better than driving in general.
- **It clipped corners by 4 cm.** The cost of being near the white line was too small, then far too big, which wrecked
  a run.
- **Practice and tests used different physics steps.** The coarse steps alone made the LQR finish 7 of 21 tracks instead
  of 12. A better formula made both accurate at no extra cost.
- **The first LQR was too easy to beat.** Tuning it on the practice tracks took it from 4.3% off to 2.9%.
- **Knowing the grip didn't help much.** A driver told the exact grip was no quicker on a slippery track than one given
  the same extra practice without being told (two tracks, one run each). So we didn't build it a memory.

## What's simplified

- No suspension, weight transfer, tyre heat or wear, bumps, hills or other cars.
- The car's centre must stay a metre inside the white lines, which ignores its angle.

## Run it

It all runs on a CPU. You need [`uv`](https://docs.astral.sh/uv/); everything else installs on the first run. Tracks download when
first needed. On Linux with no screen, videos also need `sudo apt install libegl1 libegl-mesa0`.

```bash
cd RL/racing
uv run compare.py policies/general.pt policies/practised policies/copied.pt   # the tables above (20 minutes or so the first time)
uv run film.py race policies/practised/Suzuka.pt Suzuka race.mp4              # all three cars, as in the video above
uv run film.py lap policies/practised/Monza.pt Monza monza.mp4                # one car and the ghost, in 3D
uv run film.py line policies/practised/Spa.pt Spa spa.png                     # the racing line from above
```

To practise at another circuit (`uv run track.py list` shows them all), or start from nothing:

```bash
uv run polish.py runs/sochi 80 policies/general.pt Sochi     # practise at one circuit
uv run drive.py train runs/new 60                            # trial and error, from nothing
uv run polish.py runs/better 60 runs/new/best.pt             # then calculus
uv run imitate.py runs/copy 40                               # or copy the LQR first; first solves about 290 plans, which takes 15 minutes or more
```

The general driver took several hours of practice, in stages, while the code was still changing. These
commands follow the same path and have each been tried briefly, but not run from start to finish, so expect
different numbers.

| File | What it does |
|---|---|
| `track.py` | loads the circuits and makes the bent copies |
| `car.py` | the car's equations |
| `drive.py` | the simulator, the policy and trial-and-error learning |
| `polish.py` | learning from the slope of the physics |
| `imitate.py` | learning by copying the LQR |
| `best.py` | the fastest possible lap |
| `compare.py` | the LQR driver and the results table |
| `film.py` | videos and pictures |

Track layouts come from the [TUM racetrack database](https://github.com/TUMFTM/racetrack-database) (LGPL-3.0). They
aren't stored here.

## Next

- **Two cars racing each other.**
- **Quicker at new circuits**, without the practice session.
