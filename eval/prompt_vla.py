"""Runs on the Colab VM: a chain of prompts in one LIBERO scene. Normally started by ./vla.

python prompt_vla.py --suite libero_goal --out DIR --jobs '[{"name":"x","prompt":"turn on the stove","scene":"turn on the stove"}]'
"""

import argparse, gc, json, os, time, traceback

os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path

import torch
from lerobot.envs import make_env_pre_post_processors
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_task_env
from lerobot.policies import make_pre_post_processors
from lerobot.policies.factory import PreTrainedConfig, get_policy_class
from lerobot.scripts.lerobot_eval import rollout
from lerobot.sim.integrations.libero import LiberoEnv
from lerobot.utils.io_utils import write_video
from lerobot.utils.random_utils import set_seed
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import bddl_utils

PINNED = {
    "lerobot/smolvla_libero": "1611e7bf8e0769ca05e39c7604fdee32a96dd82d",
    "lerobot/smolvla_base": "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6",
    "lerobot/xvla-libero": "8e6aeef01f634f5d3b5be4340328f19cc2c25a65",
}
# Not trained on LIBERO, so it has no settings for this arm: borrow input/output shapes and scaling.
BORROW = {"lerobot/smolvla_base": "lerobot/smolvla_libero"}
ABSOLUTE = {"xvla"}  # model types that output target positions instead of relative moves
now = {}  # settings of the current run, read by the two patches below
_reset, _step = LiberoEnv.reset, LiberoEnv.step


def positions(sim):
    return {n: sim.sim.data.body_xpos[i].copy() for n, i in sim.obj_body_id.items()}


def reset(self, seed=None, **kw):
    self._ensure_env()
    sim = self._env.env
    sim.parsed_problem["goal_state"] = now["goal_state"]  # what counts as success
    self.control_mode = now["control_mode"]
    if now["reset"]:
        self.init_state_id = now["layout"]
        out = _reset(self, seed=seed, **kw)
    else:  # hand back the scene exactly as the previous run left it
        for robot in self._env.robots:
            robot.controller.use_delta = self.control_mode == "relative"
        out = self._format_raw_obs(sim._get_observations()), {"is_success": False}
    sim.ignore_done = True  # lift the simulator's 1000-step cap, for long chains
    now["sim"], now["start"] = sim, positions(sim)
    return out


def step(self, action):
    obs, reward, terminated, truncated, info = _step(self, action)
    return obs, reward, terminated and now["stop_on_success"], truncated, info


LiberoEnv.reset, LiberoEnv.step = reset, step

loaded = {}
# Changed versions of a model, to test in the same way: name -> function that takes the loaded policy and returns
# the changed one. Another script can import this one, add to VARIANTS, call main(), and name one in a job's "variant".
VARIANTS = {}


def load(model, variant=None):
    """Load a checkpoint ("repo" or "repo@revision"), keeping only one in GPU memory."""
    if variant is not None and variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; available: {sorted(VARIANTS)}")
    key = model, variant
    if key not in loaded:
        loaded.clear()
        gc.collect()
        torch.cuda.empty_cache()
        repo, _, rev = model.partition("@")
        rev = rev or PINNED.get(repo)
        src = BORROW.get(repo, repo)
        src_rev = PINNED.get(src) if src != repo else rev
        config = PreTrainedConfig.from_pretrained(src, revision=src_rev)
        policy = (
            get_policy_class(config.type).from_pretrained(repo, config=config, revision=rev).to("cuda").eval()
        )
        if variant is not None:
            policy = VARIANTS[variant](policy)
        pre, post = make_pre_post_processors(policy.config, pretrained_path=src, pretrained_revision=src_rev)
        passes = next(
            (
                k
                for k in ("num_steps", "num_inference_steps", "num_denoising_steps")
                if hasattr(policy.config, k)
            ),
            None,
        )
        loaded[key] = (
            policy,
            pre,
            post,
            policy.config.n_action_steps,
            passes,
            passes and getattr(policy.config, passes),
        )
    return loaded[key]


def find_goal(text):
    """The success condition of the LIBERO task called `text`."""
    for suite in ("libero_goal", "libero_object", "libero_spatial", "libero_10"):
        for t in benchmark.get_benchmark_dict()[suite]().tasks:
            if t.language == text:
                path = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
                return bddl_utils.robosuite_parse_problem(path)["goal_state"]
    raise ValueError(f"unknown goal: {text}")


def run(env, cfg, j, out):
    t = time.time()
    policy, pre, post, replan, passes, default_passes = load(j["model"], j["variant"])
    absolute = policy.config.type in ABSOLUTE
    now.update(
        j,
        goal_state=find_goal(j.get("goal") or j["scene"]),
        control_mode="absolute" if absolute else "relative",
    )
    policy.config.n_action_steps = j["replan_every"] or replan
    if policy.config.n_action_steps > policy.config.chunk_size:
        raise ValueError(f"replan_every can be at most {policy.config.chunk_size} for this model")
    if j["denoise_steps"] and not passes:
        raise ValueError("this model has no denoise_steps setting")
    if passes:
        setattr(policy.config, passes, j["denoise_steps"] or default_passes)
    env_pre, env_post = make_env_pre_post_processors(env_cfg=cfg, policy_cfg=policy.config)
    frames, steps = [], 0

    def hook(obs):
        nonlocal steps
        steps += 1
        obs["task"] = [j["prompt"]]  # <- the prompt override
        if j["video"]:
            views = [obs[f"observation.images.{k}"][0] for k in ("image", "image2")]
            frames.append((torch.cat(views, dim=2).clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu())
        return env_pre(obs)

    set_seed(j["seed"])
    r = rollout(env, policy, hook, env_post, pre, post, seeds=[j["seed"]], max_episode_steps=j["max_steps"])
    if j["video"]:
        write_video(str(out / f"{j['name']}.mp4"), torch.stack(frames).numpy(), j["video_fps"])
    end = positions(now["sim"])
    moved = sorted(n for n, p in now["start"].items() if ((end[n] - p) ** 2).sum() ** 0.5 > 0.05)
    return {
        "name": j["name"],
        "success": bool(r["success"].any()),
        "steps": steps,
        "moved": moved,
        "sec": round(time.time() - t),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suite", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(a.jobs)
    task_id = [t.language for t in benchmark.get_benchmark_dict()[a.suite]().tasks].index(jobs[0]["scene"])
    # max_steps is set per run
    cfg = LiberoEnvConfig(task=a.suite, task_ids=[task_id], episode_length=1_000_000)
    env = make_task_env(cfg, a.suite, task_id, n_envs=1)
    broken = False
    for j in jobs:
        j = {
            "layout": 0,
            "seed": 0,
            "max_steps": 300,
            "reset": True,
            "stop_on_success": True,
            "replan_every": None,
            "denoise_steps": None,
            "video_fps": 20,
            "video": True,
            "variant": None,
            **j,
        }
        try:
            if broken and not j["reset"]:
                raise RuntimeError("the run it continues from failed")
            print("RESULT", json.dumps(run(env, cfg, j, out)), flush=True)
            broken = False
        except Exception as e:  # one bad run should not lose the others
            broken = True
            traceback.print_exc()
            print(
                "RESULT",
                json.dumps({"name": j["name"], "error": f"{type(e).__name__}: {e}"[:600]}),
                flush=True,
            )
    env.close()


if __name__ == "__main__":
    main()
