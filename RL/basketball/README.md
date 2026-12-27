# Basketball

Can a Unitree G1 humanoid learn to shoot hoops, in simulation?

![The G1 scores from 2 m and from the free-throw line, then misses a three](docs/first_shots.gif)

## So far: finding single shots

There is **no learning yet**. For each shot, a search tried about 1,900 arm swings and kept the best one.

| Shot | Result | Scores with small errors added |
|---|---|---|
| 2 m, 1.8 m hoop, small ball | Scored | 47/100 |
| Free throw (4.2 m), 3.05 m hoop, full-size ball | Scored | 13/100 |
| Three-pointer (7.2 m), 3.05 m hoop, full-size ball | Just short | not tested |

- Its hardest throw with a full-size ball was 9.6 m/s. A three-pointer needs about 9.4.
- One memorised throw is fragile: tiny changes in timing, arm angles, motors or ball weight make most free throws
  miss. That's the case for training a policy.

## Next: training a policy

Tell the robot where the hoop is, let it practise from many spots with those errors included, and reward it for
getting the ball close to the hoop while staying on its feet.

## Run it

Runs on a laptop, no GPU needed. You need [`uv`](https://docs.astral.sh/uv/), and `ffmpeg` for videos.

```bash
uv run throw.py film  full shots/free_throw.json 4.19 3.05 free_throw.mp4   # replay a saved shot
uv run throw.py check full shots/free_throw.json 4.19 3.05                  # repeat it with small errors
uv run throw.py shot  full my_shot.json 3 3.05                              # search for a new one, about a minute
uv run throw.py max   full hardest.json                                     # hardest throw
```

## What's simplified

- The ball is fixed to the hand until release, so there's no gripping.
- Only the right arm throws. NVIDIA's GR00T balance controller runs the legs and waist.
- Motors have torque and speed limits, but keep full torque until top speed. Real ones fade sooner, so a real G1
  would probably throw less hard.

The robot model comes from [LeRobot](https://huggingface.co/lerobot/unitree-g1-mujoco), and the physics from
[MuJoCo](https://github.com/google-deepmind/mujoco).
