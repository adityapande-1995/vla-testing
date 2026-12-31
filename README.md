# vla-testing

Experiments with robots and AI in simulation.

| Folder | What's in it | Runs on |
|---|---|---|
| [`eval`](eval) | Give a robot arm a text prompt and compare how different AI models do | A Google Colab GPU, from your terminal |
| [`RL`](RL) | Robots and cars that learn by practising: a humanoid shooting [basketball](RL/basketball), and a car [racing](RL/racing) on real circuits | A laptop. Whole-body basketball training needs a GPU |

| Comparing models | Basketball | Racing |
|---|---|---|
| ![Three models trying to put two cans in a basket](eval/docs/highlights.gif) | ![A humanoid robot learning to shoot hoops](RL/basketball/docs/form.gif) | ![A self-taught race car, a classical controller and the fastest possible lap at Suzuka](RL/racing/docs/race.gif) |

## Requirements

You install these yourself:

| | `eval` | `RL` |
|---|---|---|
| [`uv`](https://docs.astral.sh/uv/) (Python and packages) | yes | yes |
| [`ffmpeg`](https://ffmpeg.org) (videos) | yes | yes |
| [`colab` CLI](https://github.com/googlecolab/google-colab-cli), signed in | yes, to use Colab | no |
| GPU | a Colab one, or your own Linux machine with NVIDIA | only for whole-body training |

The rest is installed for you on the first run:

| | What it does | Used by |
|---|---|---|
| [MuJoCo](https://github.com/google-deepmind/mujoco) | physics simulator | both |
| [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) | runs thousands of simulated robots on a GPU | `RL` |
| [LeRobot](https://github.com/huggingface/lerobot) | runs the robot AI models | `eval` |
| [LIBERO](https://libero-project.github.io) and [robosuite](https://robosuite.ai) | robot arm, scenes and tasks | `eval` |
| [PyTorch](https://pytorch.org) | runs and trains neural networks | both |
| [ONNX Runtime](https://onnxruntime.ai) | runs the arm-only humanoid's balance controller | `RL` |

Model weights and robot files download from [Hugging Face](https://huggingface.co). No account is needed for the
ones used here.

Each folder has its own README with results and how to run it.
