# colab-robots

Prompt a simulated robot arm (SmolVLA in the LIBERO simulator) on a Colab GPU and get a video back.

    ./vla experiment.yaml                 # run everything in a config file
    ./vla "put the bowl on the plate"     # one prompt
    ./vla --list                          # available scenes
    ./vla --stop                          # turn off a GPU left on with keep / --keep

## Local mode: on a machine with its own GPU

Linux with an NVIDIA GPU, `git` and `uv`. No Colab CLI needed:

    git clone <this repo> && cd colab-robots
    ./setup.sh                            # once, installs into .vla/
    ./vla experiment.yaml --mode local

Or set `mode: local` in the file. The `remote` block is then ignored, and nothing turns the machine off for you.

## Remote mode (default): from your laptop, on Colab

Needs [`uv`](https://docs.astral.sh/uv/) and the `colab` CLI, signed in. Runs use Colab credits. The GPU is
turned off after each run unless `keep` is set; if the terminal closes mid-run, use `./vla --stop`.

| File | |
|---|---|
| `vla` | the command: starts the GPU, runs, downloads videos, stops the GPU |
| `setup.sh` | installs everything on the GPU machine |
| `experiment.yaml` | example config with every setting explained |
| `prompt_vla.py` | runs on the GPU machine: simulator + model loop |
| `requirements.lock.txt` | exact package versions |
| `scenes.tsv` | scene names |
| `prompt_vla.ipynb` | standalone notebook version (has its own older copy of the script) |

Videos and `results.jsonl` go to `videos/`, which is not in git. `scene_goal_reached` only checks the scene's
own task, so judge other prompts by the video.

**Status:** the notebook has been run on a T4. `vla`, `setup.sh` and the current `prompt_vla.py` have only been tested with
stand-ins, not yet on a real GPU.
