# Basketball

Can a Unitree G1 humanoid learn to shoot hoops, in simulation?

![The robot before practice, partway and at the end, from the side and from behind](docs/learning.gif)

*The same four spots before practice, after 17,280 shots and after 180,480. Top: side view. Bottom: from behind.*

## Results

After about 25 minutes of practice on a laptop, it scores **95%** of the time from spots it never practised: 2 to 4 m
from a real-height hoop (3.05 m), up to 15 degrees to either side, with a full-size ball.

| Practice shots | Scored | Scored with small errors added |
|---|---|---|
| 0 | 0% | 0% |
| 17,280 | 12% | 7% |
| 70,656 (end of round 1) | 52% | 18% |
| **180,480 (end of round 2)** | **95%** | **30%** |

Each row is 240 shots, and it never fell over. The small errors are in release timing (about 4 ms), arm angles, motor
strength and ball weight. That column is the better guide to real life.

## How it learns

- **The policy** is a small neural network (about 5,400 parameters) written in PyTorch. It's told the distance and angle
  to the hoop, and picks 16 numbers that describe one throw: wind-up pose, end pose, swing time and release time.
- **The learning method** is PPO, a common reinforcement learning algorithm. Shots that land closer than expected make
  similar throws more likely.
- **The reward** is for landing close to the hoop and staying on its feet. Round 2 puts more weight on accuracy.
- **Balance** isn't learned here: NVIDIA's ready-trained GR00T controller runs the legs and waist.

## Next

- **A higher arc.** Shots come down at about 38 degrees, and need at least 32 to go in without touching the rim. That
  leaves little room for error.
- **Human form.** Copy the style of a real jump shot from video.

## Run it

Runs on a laptop, no GPU needed. You need [`uv`](https://docs.astral.sh/uv/), and `ffmpeg` for videos. MuJoCo, PyTorch,
ONNX Runtime and the robot files install or download on the first run.

```bash
uv run train.py film policies learning.mp4                        # film the trained robot
uv run train.py test policies                                     # score it, about a minute
uv run train.py train runs/first 600                              # round 1: learn from scratch, 10 minutes
FINE=1.5 uv run train.py more runs/second 900 runs/first/NNNN.pt  # round 2: use the last file from round 1
```

## Before learning: single shots by search

`throw.py` tries about 1,900 arm swings for one spot and keeps the best. It showed the robot is strong enough: its
hardest throw with a full-size ball was 9.6 m/s, and a three-pointer needs about 9.4.

![Three shots found by search](docs/first_shots.gif)

| Shot | Result | Scored with small errors added |
|---|---|---|
| 2 m, 1.8 m hoop, small ball | Scored | 47/100 |
| Free throw (4.2 m), 3.05 m hoop, full-size ball | Scored | 13/100 |
| Three-pointer (7.2 m), 3.05 m hoop, full-size ball | Just short | not tested |

```bash
uv run throw.py film  full shots/free_throw.json 4.19 3.05 free_throw.mp4   # replay a saved shot
uv run throw.py check full shots/free_throw.json 4.19 3.05                  # repeat it with small errors
uv run throw.py shot  full my_shot.json 3 3.05                              # search for a new one, about a minute
```

## What's simplified

- The robot makes one decision per shot. It doesn't correct the swing on the way, and it's told where the hoop is
  instead of using a camera.
- The ball is fixed to the hand until release, so there's no gripping.
- Only the right arm throws. NVIDIA's GR00T balance controller runs the legs and waist.
- Motors have torque and speed limits, but keep full torque until top speed. Real ones fade sooner, so a real G1
  would probably throw less hard.

The robot model comes from [LeRobot](https://huggingface.co/lerobot/unitree-g1-mujoco), and the physics from
[MuJoCo](https://github.com/google-deepmind/mujoco).
