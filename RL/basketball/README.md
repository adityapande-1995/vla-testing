# Basketball

Can a Unitree G1 humanoid learn to shoot hoops, in simulation?

![The whole-body robot falling over before practice, then missing, then scoring four times](docs/wholebody.gif)

*From side, behind and close up: before practice, after about 0.2 and 0.9 million practice shots, and four spots after
2.4 million.*

![The robot dips the ball, pushes it up and scores from four spots, facing the hoop](docs/form.gif)

*The newer one, which learned using a human's shooting motion as a reference.*

There are three robots here, all tested from spots 2 to 4 m from a real-height hoop (3.05 m), up to 15 degrees to either
side, with a full-size ball:

| | Learns | Trained on | Scored | With small errors added |
|---|---|---|---|---|
| **Whole-body** | everything, including standing up | a Colab T4 GPU, about 1.5 hours | **100%** | **84%** |
| **Whole-body, human form** | the same, staying close to a human's shooting motion | a Colab T4 GPU, about 1.7 hours with dead ends | **100%** | **57%** |
| Arm-only | one arm swing | a laptop, about 25 minutes | 95% | 30% |

Each score is 240 shots, though not the same 240 for each. None of the robots fell over. The small errors are in release
timing (about 4 ms), arm angles, motor strength and ball weight. That column is the better guide to real life.

## The whole-body robot

One neural network runs all 29 joints, 50 times a second. Nobody shows it how to stand or
throw.

| Practice shots (about) | Scored | With small errors | Stayed up |
|---|---|---|---|
| 0 | 0% | 0% | 0% |
| 0.2 million | 0% | 2% | 100% |
| 0.9 million | 59% | 25% | 100% |
| **2.4 million** | **100%** | **84%** | **100%** |

- **The policy** has about 223,000 parameters. It sees its joints, its balance, the ball and where the hoop is.
- **The learning method** is PPO, with 4,096 simulated robots practising at once in
  [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp).
- **The reward** is for shots that land close to the hoop with a high arc, and for staying up. It loses points for
  falling, jerky or forceful movement, and leaning the ball or its arms on its body.
- **The tests** use ordinary MuJoCo with the robot's detailed shape, a solid hoop and limits on motor speed, which is
  stricter than training. In a 40-shot check, every basket went in off the rim and none off the backboard.

### What went wrong on the way

- **It cheated.** The first version scored on every shot under the training rules by swinging the ball *through its own hips*, because the
  simulator wasn't checking for that. Under the strict rules it scored 0%. Making the body solid fixed it.
- **It leaned on its hip.** The next one braced the ball on its body, which only worked with the simplified body shape
  used in training. Taking points off for touching fixed that.
- **All the robots shot at the same moment**, so each learning step saw only one part of the throw and progress
  stalled. Staggering them fixed it.
- **Polishing made it worse.** Extra practice with less randomness brought shots closer on average, but flatter, and it
  scored less. The version here is from before that.

## The whole-body robot with human form

The first whole-body robot scores, but it doesn't look like a basketball shot: it turns about 140 degrees away from the
hoop before letting go. This one learned using a human's shooting motion as a reference. It dips the ball, pushes it up
in one motion with the other hand raised, and faces the hoop, with its chest turning up to about 38 degrees on the way.

- **The reference** sets the target pose at every moment, and the policy learns corrections to it. The legs, body and
  guide arm come from the human motion. The shooting arm's path was planned separately, because the original
  was too slow for the robot to reach the hoop.
- **The reward** adds points for staying close to the reference, facing the hoop and letting go high.
- **The score** is 100%, or 57% with small errors. It's less forgiving than the first robot because the push is so
  quick: in a 24-shot check of an earlier version, letting go 4 ms late halved its score.
- **It lets go at about 1.23 m**, roughly face height. A person would let go above their head.

What went wrong on the way:

- **It shot backwards.** The form score compared joint angles, not which way the body faced, so spinning round and
  throwing over its shoulder counted as good form. Turning too far from the hoop now ends the attempt.
- **Training scored shots 8 ms too early**, before the ball really left the hand, so every shot landed short. Fixing that
  took an earlier version from 0% to 100% in under five minutes.
- **More training made it worse.** After that it kept improving in training, but fell to 29% in the stricter test.
  The two simulators still differ slightly. The version here is the first one saved after the fix.

## The arm-only robot

![The robot before practice, partway and at the end, from the side and from behind](docs/learning.gif)

*The same four spots before practice, after 17,280 shots and after 180,480. Top: side view. Bottom: from behind.*

After about 25 minutes of practice on a laptop, it scores **95%** of the time from spots it never practised.

| Practice shots | Scored | Scored with small errors added |
|---|---|---|
| 0 | 0% | 0% |
| 17,280 | 12% | 7% |
| 70,656 (end of round 1) | 52% | 18% |
| **180,480 (end of round 2)** | **95%** | **30%** |

Each row is 240 shots, and it never fell over. The small errors are in release timing (about 4 ms), arm angles, motor
strength and ball weight. That column is the better guide to real life.

### How it learns

- **The policy** is a small neural network (about 5,400 parameters) written in PyTorch. It's told the distance and angle
  to the hoop, and picks 16 numbers that describe one throw: wind-up pose, end pose, swing time and release time.
- **The learning method** is PPO, a common reinforcement learning algorithm. Shots that land closer than expected make
  similar throws more likely.
- **The reward** is for landing close to the hoop and staying on its feet. Round 2 puts more weight on accuracy.
- **Balance** isn't learned here: NVIDIA's ready-trained GR00T controller runs the legs and waist.

## Next

- **A sturdier human-form shot.** Score more with small errors, let go above the head, and jump.
- **Longer range.** A three-pointer is 7.2 m.

## Run it

Testing, filming and the arm-only training run on a laptop. Whole-body training needs an NVIDIA GPU. You need [`uv`](https://docs.astral.sh/uv/), and `ffmpeg` for videos.
Run the commands from this folder: the first one installs MuJoCo, PyTorch and ONNX Runtime, at the versions in `uv.lock`, and
downloads the robot files. It's the same install with or without a GPU: on Linux, PyTorch uses an NVIDIA GPU if it finds one. That
makes it large, about 6 GB there.

Whole-body:

```bash
uv run wholebody.py film policies/wholebody/trained.pt shots.mp4         # film it from four spots
uv run wholebody.py test policies/wholebody/trained.pt 240 777           # score it, about a minute
uv run wholebody.py film policies/wholebody/form.pt form.mp4             # the same for the human-form robot
uv run wholebody.py test policies/wholebody/form.pt 240 20261
uv run wholebody.py train runs/body 4320                                 # learn from scratch, on a GPU
uv run wholebody.py train runs/more 4320 4096 runs/body/last.pt          # keep going from a saved robot
```

The first trained robot came from three runs in a row, with the fixes above added along the way, so one run from scratch may
turn out differently. Test several of the saved stages: the last isn't always the best.

Arm-only:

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

- All the robots are told where the hoop is, instead of using a camera.
- The arm-only robot makes one decision per shot and doesn't correct the swing on the way.
- The ball is fixed to the hand until release, so there's no gripping.
- The whole-body robots can choose when to let go, but wait until the latest they're allowed to: 1.4 seconds, or 1.12
  with human form.
- Motors have torque and speed limits, but keep full torque until top speed. Real ones fade sooner, so a real G1
  would probably throw less hard.

The robot model comes from [LeRobot](https://huggingface.co/lerobot/unitree-g1-mujoco), and the physics from
[MuJoCo](https://github.com/google-deepmind/mujoco).
