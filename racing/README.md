# Racing

Can a car teach itself to lap a real circuit as fast as possible, in simulation?

![An orange race car stays just ahead of a purple one round Suzuka, with a view from above and a graph of the gaps](docs/race.gif)

*Suzuka: the esses, the hairpin and the finish. **Orange** taught itself to drive. **Purple** is a classical controller
(LQR). **Pale blue** is the fastest possible lap, worked out by calculation. Orange finishes in
126.72 s and purple in 127.16 s. Each drives its own lap; they are drawn together to compare, and can't touch.*

After about an hour and 20 minutes of practice at a circuit, it's **quicker than a classical racing controller** at normal
grip, and 3.0% slower than the fastest possible lap. It never sees a racing line. At a circuit it has never seen, it's 8%
slower, and goes off at about half of them.

## Results

Four circuits were kept back for testing. Times are for a flying lap at normal grip, with the gap to the fastest possible.

| | Self-taught, never been there | Self-taught, after practising there | LQR | Fastest possible |
|---|---|---|---|---|
| Monza | off the track | **111.49 s** (+2.8%) | 111.96 s (+3.2%) | 108.51 s |
| Spa | 154.56 s (+8.4%) | **147.27 s** (+3.3%) | 147.77 s (+3.6%) | 142.60 s |
| Suzuka | 133.16 s (+8.5%) | **126.72 s** (+3.3%) | 127.16 s (+3.6%) | 122.69 s |
| Silverstone | off the track | **124.53 s** (+2.7%) | 125.53 s (+3.5%) | 121.25 s |
| **Average** | 2 of 4 finished, +8.5% | 4 of 4, **+3.0%** | 4 of 4, +3.5% | |

On a slippery track the classical controller is still better. Here the gap is to the fastest possible lap at that grip:

| | Never been there | After practising there | LQR |
|---|---|---|---|
| 3% less grip | 2 of 4 finished, +8.1% | 4 of 4, +3.2% | **4 of 4, +2.6%** |
| 6% less grip | 2 of 4 finished, +7.9% | 0 of 4 | 0 of 4 |

- **LQR** is the classical approach: calculate a good lap first, then steer back towards it. It needs the car's equations
  and a new plan for each track, so it knows each circuit in advance too. That makes the "after practising" column the
  fair comparison.
- **The practised drivers are one per circuit.** Each started as the general driver and practised for 80 minutes on
  two CPU cores. The settings were chosen on other tracks, but the best moment to stop was picked on the circuit itself.

![Monza from above, twice: the learned line and the fastest possible line, coloured by speed](docs/monza_line.png)

![The same stretch of Silverstone three times: early on, before practising there and after](docs/learning.gif)

*The same stretch of Silverstone, starting together: an early version (125.8 s lap), the general driver (122.9 s) and
the one that practised there (117.5 s). Filmed with an earlier, simpler car, so these times don't match the table.*

## How it works

For the equations, the inputs and outputs, and how the LQR is built, see [the maths behind the two drivers](FORMULATION.md).

- **The tracks** are 25 real circuits: 21 to practise on and 4 for testing. Practice also uses 270 bent copies, so
  there are always new corners.
- **The car** is a 2D model of a GT car: 1,300 kg, 380 kW, slick tyres that slide past their limit, and downforce. Weight
  moves to the front under braking, to the rear under power and to the outside in corners, and heavily loaded tyres grip
  less per kilo. MuJoCo only draws the 3D video.
- **The policy** is a neural network with about 82,000 parameters. 25 times a second it sees the car's motion and
  the next 300 m of road, and picks a steering angle and pedal position.
- **The reward** is distance covered, minus points for going off or getting very close to a white line.
- **Learning starts with trial and error** (PPO), then switches to calculus. The simulator is made of smooth formulas, so
  PyTorch can work backwards through two seconds of driving and say how each input changed the distance
  ([short-horizon actor-critic](https://arxiv.org/abs/2204.07137)).
- **The fastest possible lap** comes from an optimiser (CasADi and IPOPT) using the same car. It's the best of
  several attempts, not a proven limit.

## Two cars racing

![The orange car pulls out from behind a purple one at Spa and goes past](docs/pass.gif)

*Spa: both cars think ahead. Purple has 20% less engine power.*

The driver never learnt about other cars. Instead, about eight times a second it imagines ten moves (left, right, wait and so on),
each for the next four seconds, and takes the best. It doesn't know what the other car will do, so it guesses from watching. A car in
front holds its line unless the other is alongside. Close behind another car there is up to 30% less drag, as in real slipstreams.

Each number is out of 24 races, starting up to 40 m behind, all round the track:

| The car in front | Monza | Silverstone | Spa | Suzuka |
|---|---|---|---|---|
| LQR, 23% less grip, 40% less power | 24 | 23 | 24 | 20 |
| LQR, 23% less grip, 20% less power | 21 | 24 | 20 | 24 |
| LQR, 15% less grip, 20% less power | 24 | 20 | 13 | 20 |
| LQR, 15% less grip | 1 | 7 | 7 | 1 |
| Thinking too, 20% less power | 20 | 16 | 24 | 0 |
| LQR at full speed | 0 | 0 | 0 | 0 |

The last two rows are two-minute races, the others one minute. In nearly all the rest it stayed stuck behind: in these 576 races it touched
8 times and went off 4 times. When two identical cars started side by side, 89 of 96 races were clean.

- **It can't pass a car that's about as fast as itself**, and only sometimes one that's as fast on the straights.
- **Nobody defends.** The car in front never moves over to block.
- **It uses each circuit's practised driver**, and the settings were chosen at Hockenheim, not at these four.

## What went wrong on the way

- **Trial and error got stuck at about 10% off.** Slowing down everywhere was the easiest way to stop crashing. Using the
  slope of the physics fixed that.
- **Copying didn't work.** With the first car, a driver that copied the LQR and then improved by trial and error finished
  2 of the 4 test circuits, 9.0% off. The LQR is so close to the limit that tiny copying errors made the car slide, and it can't
  show how to recover from a slide. It also learned its practice tracks better than driving in general.
- **It clipped corners by 4 cm.** The cost of being near the white line was too small, then far too big, which wrecked
  a run.
- **Practice and tests used different physics steps.** The coarse steps alone made the LQR finish 7 of 21 tracks instead
  of 12. A better formula made both accurate at no extra cost.
- **The first LQR was too easy to beat.** Tuning it on the practice tracks took it from 4.3% off to 2.9%.
- **A more realistic car broke every driver.** The first car had no weight shift. Adding it made the fastest laps about 4%
  slower, and all the drivers went off. The self-taught ones needed retraining, and the LQR finished only 6 of 21 practice
  tracks until it was retuned to correct the car's rotation harder. Now it finishes all 21.
- **Knowing the grip didn't help much.** With the first car, a driver told the exact grip was no quicker on a slippery track than one given
  the same extra practice without being told (two tracks, one run each). So we didn't build it a memory.
- **It couldn't learn to overtake by practice alone.** In ten attempts it either hit the other car or gave up and sat behind it. The best
  got past cleanly in about half its races, and only against the slower cars. `duel.py` keeps that attempt.

## What's simplified

- No suspension movement, tyre heat or wear, bumps or hills. A slipstream only cuts drag: it doesn't cost any downforce.
- The car's centre must stay a metre inside the white lines, which ignores its angle.

## Run it

It all runs on a CPU. You need [`uv`](https://docs.astral.sh/uv/); the packages install on the first run, and tracks
download when first needed. On Linux with no screen, videos also need `sudo apt install libegl1 libegl-mesa0`.

Run the commands from this folder:

```bash
uv run compare.py policies/general.pt policies/practised   # the tables above (35 minutes or so the first time)
uv run film.py race policies/practised/Suzuka.pt Suzuka race.mp4              # all three cars, as in the video above
uv run film.py lap policies/practised/Monza.pt Monza monza.mp4                # one car and the ghost, in 3D
uv run film.py line policies/practised/Spa.pt Spa spa.png                     # the racing line from above
uv run think.py policies/practised/Spa.pt Spa                                 # two cars racing: the table above (about 40 minutes a track)
uv run film.py pass policies/practised/Spa.pt Spa pass.mp4 weak 5248.8 46 76  # the pass in the video above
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

Only some of this is reinforcement learning (RL):

| | File | What it does |
|---|---|---|
| **The world** | `track.py` | loads the circuits and makes the bent copies |
| | `car.py` | the car's equations |
| **Learning by practice (RL)** | `drive.py` | the simulator, the policy and trial-and-error learning |
| | `polish.py` | learning from the slope of the physics |
| | `duel.py` | the attempt to learn overtaking by practice |
| **Learning by copying** | `imitate.py` | copies the LQR |
| **Calculating** | `best.py` | the fastest possible lap |
| | `compare.py` | the LQR driver and the results table |
| | `think.py` | racing another car by thinking ahead, using a self-taught driver |
| **Showing** | `film.py` | videos and pictures |

Track layouts come from the [TUM racetrack database](https://github.com/TUMFTM/racetrack-database) (LGPL-3.0). They
aren't stored here.

## To do

- [ ] **Defend:** the car in front should be able to move over and block.
- [ ] **Set up a pass:** for example, get a better run out of the corner before a straight. This is the best chance of getting past
  the LQR at full speed, which it has never managed.
- [ ] **Race more than two cars.**
- [ ] **Be quicker at new circuits**, without the practice session.
- [ ] **Try MPC** (model predictive control) as another classical driver: work out the best next few seconds from the car's
  equations, many times a second, instead of steering back to a fixed plan like the LQR. It might cope better when there's
  less grip than planned.
