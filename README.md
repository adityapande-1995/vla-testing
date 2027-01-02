# vla-testing

Experiments with robots, cars and AI in simulation. There are three separate projects:

| Folder | What's in it | Result so far |
|---|---|---|
| [`eval`](eval) | Give a robot arm a text prompt and compare how different ready-made AI models do | X-VLA did best: 4 of 5 on the longer of two tasks, against 2 of 5 for SmolVLA |
| [`basketball`](basketball) | A Unitree G1 humanoid teaches itself to stand and shoot hoops | 100% from 2 to 4 m, or 84% with small errors added |
| [`racing`](racing) | A race car teaches itself to lap real circuits, against a classical controller and the fastest possible lap | After about 80 minutes of practice at a circuit, it beats the classical controller at normal grip and is 3.0% off the fastest possible |

| Comparing models | Basketball | Racing |
|---|---|---|
| ![Three models trying to put two cans in a basket](eval/docs/highlights.gif) | ![A humanoid robot learning to shoot hoops](basketball/docs/form.gif) | ![A self-taught race car, a classical controller and the fastest possible lap at Suzuka](racing/docs/race.gif) |

Each project installs its own packages, so you can use one without the others. Go into its folder and follow the README
there, which has the full results and how to run it. The one shared piece is [`common/colab.py`](common/colab.py), which
runs commands on a Google Colab GPU. So far only `eval` uses it.

## Requirements

You install these yourself:

| | `eval` | `basketball` | `racing` |
|---|---|---|---|
| [`uv`](https://docs.astral.sh/uv/) (Python and packages) | yes | yes | yes |
| [`ffmpeg`](https://ffmpeg.org) | yes | for videos | no, it brings its own |
| [`colab` CLI](https://github.com/googlecolab/google-colab-cli), signed in | yes, to use Colab | no | no |
| NVIDIA GPU | a Colab one, or your own Linux machine | only to train the whole-body robot | no |

The rest is installed for you on the first run:

| | What it does | Used by |
|---|---|---|
| [MuJoCo](https://github.com/google-deepmind/mujoco) | physics simulator (in `racing`, it only draws the videos) | all three |
| [PyTorch](https://pytorch.org) | runs and trains neural networks | all three |
| [LeRobot](https://github.com/huggingface/lerobot) | runs the robot AI models | `eval` |
| [LIBERO](https://libero-project.github.io) and [robosuite](https://robosuite.ai) | robot arm, scenes and tasks | `eval` |
| [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) | runs thousands of simulated robots on a GPU | `basketball` |
| [ONNX Runtime](https://onnxruntime.ai) | runs the arm-only humanoid's balance controller | `basketball` |
| [CasADi](https://web.casadi.org) | works out the fastest possible lap | `racing` |

Model weights and robot files download from [Hugging Face](https://huggingface.co), and track layouts from the
[TUM racetrack database](https://github.com/TUMFTM/racetrack-database). No account is needed for the ones used here.
