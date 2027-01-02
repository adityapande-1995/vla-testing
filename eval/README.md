# Model comparison

Prompt a simulated robot arm in plain English, run it on a Google Colab GPU from your terminal, and get a video
back. Change one line to swap the AI model, and compare models side by side.

![Three models trying to put two cans in a basket, side by side](docs/highlights.gif)

*One prompt, three models: only X-VLA gets both cans in the basket. Top: main camera. Bottom: wrist camera. 4x speed.*

## Results

23 runs on a Colab T4, about 2 compute units:

| Task | SmolVLA base | SmolVLA, trained on LIBERO | X-VLA, trained on LIBERO |
|---|---|---|---|
| Put the soup in the basket | 0/3 | 3/3 | **3/3** |
| Put the soup *and* the tomato sauce in the basket | 0/1 | 2/5 | **4/5** |
| Asked for the milk, in the soup scene | 0/1 | 0/1 | 0/1 |

Training on the robot matters most, and X-VLA did better on the longer task. But asked for the milk, both trained
models still went for the soup: they seem to follow the scene more than the prompt. These are small samples, so
treat them as a demo, not a benchmark.

## Quick start

Run these from this folder. You need [`uv`](https://docs.astral.sh/uv/), `ffmpeg`, and Google's
[`colab` CLI](https://github.com/googlecolab/google-colab-cli), signed in.

```bash
./vla experiment.yaml        # rent a GPU, run, download the videos, turn the GPU off
./vla compare_models.yaml    # the comparison above
./vla list                   # available scenes
./vla stop                   # turn the GPU off yourself, if a run was cut short
```

Everything is set in the YAML file:

```yaml
runs:
  - prompt: put the bowl on the plate
    scene: turn on the stove
    model: [lerobot/smolvla_libero, lerobot/xvla-libero]
    layout: [0, 1, 2]        # lists try every combination
```

See [`experiment.yaml`](experiment.yaml) for every setting. Results go to `videos/`.

**Have your own Linux machine with an NVIDIA GPU?** Set `mode: local` in the YAML file. This mode hasn't been
tried on a real machine yet.

## Requirements

- **On your computer:** `uv`, `ffmpeg` and the `colab` CLI.
- **On the GPU machine, installed by `setup.sh`:** Python 3.12, LeRobot 0.7.2, MuJoCo, robosuite, LIBERO, PyTorch and
  Transformers. Exact versions are in [`requirements.lock.txt`](requirements.lock.txt).

## How it works

`vla` sets up the machine with `setup.sh` and runs `prompt_vla.py` there, using
[`common/colab.py`](../common/colab.py) to rent and follow the Colab machine. That script loops: camera images and your
prompt go into the model, small hand movements come out, and the simulator carries them out.

Built on [LeRobot](https://github.com/huggingface/lerobot) (models and simulator integration) and
[LIBERO](https://libero-project.github.io) (scenes and tasks, on MuJoCo).
