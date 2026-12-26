"""Runs on the Colab VM: a chain of prompts in one LIBERO scene. Normally started by ./vla.

python prompt_vla.py --suite libero_goal --out DIR --jobs '[{"name":"x","prompt":"turn on the stove","scene":"turn on the stove"}]'
"""
import argparse, gc, json, os, time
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
from libero.libero import benchmark

PINNED = {"lerobot/smolvla_libero": "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"}
now = {}  # settings of the current run, read by the two patches below
_reset, _step = LiberoEnv.reset, LiberoEnv.step

def reset(self, seed=None, **kw):
    if now["reset"]:
        self.init_state_id = now["layout"]
        out = _reset(self, seed=seed, **kw)
        self._env.env.ignore_done = True  # lift the simulator's 1000-step cap, for long chains
        return out
    # reset: false -> hand back the scene exactly as the previous run left it
    return self._format_raw_obs(self._env.env._get_observations()), {"is_success": False}

def step(self, action):
    obs, reward, terminated, truncated, info = _step(self, action)
    return obs, reward, terminated and now["stop_on_success"], truncated, info

LiberoEnv.reset, LiberoEnv.step = reset, step

loaded = {}
def load(model):
    """Load a checkpoint ("repo" or "repo@revision"), keeping only one in GPU memory."""
    if model not in loaded:
        loaded.clear(); gc.collect(); torch.cuda.empty_cache()
        repo, _, rev = model.partition("@")
        rev = rev or PINNED.get(repo)
        kind = PreTrainedConfig.from_pretrained(repo, revision=rev).type
        policy = get_policy_class(kind).from_pretrained(repo, revision=rev).to("cuda").eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=repo, pretrained_revision=rev)
        loaded[model] = policy, pre, post, (policy.config.n_action_steps, getattr(policy.config, "num_steps", None))
    return loaded[model]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", required=True)
    p.add_argument("--out", default="/content/demo")
    p.add_argument("--suite", required=True)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(a.jobs)

    goals = [t.language for t in benchmark.get_benchmark_dict()[a.suite]().tasks]
    task_id = goals.index(jobs[0]["scene"])
    cfg = LiberoEnvConfig(task=a.suite, task_ids=[task_id], episode_length=1_000_000)  # max_steps is set per run
    env = make_task_env(cfg, a.suite, task_id, n_envs=1)

    for j in jobs:
        t = time.time()
        j = {"model": "lerobot/smolvla_libero", "layout": 0, "seed": 0, "max_steps": 300, "reset": True,
             "stop_on_success": True, "replan_every": None, "denoise_steps": None, "video_fps": 20, **j}
        now.update(j)
        policy, pre, post, (replan, denoise) = load(j["model"])
        policy.config.n_action_steps = j["replan_every"] or replan
        if policy.config.n_action_steps > policy.config.chunk_size:
            raise ValueError(f"replan_every can be at most {policy.config.chunk_size} for this model")
        if j["denoise_steps"]:
            if denoise is None: raise ValueError("this model has no denoise_steps setting")
            policy.config.num_steps = j["denoise_steps"]
        elif denoise is not None:
            policy.config.num_steps = denoise
        env_pre, env_post = make_env_pre_post_processors(env_cfg=cfg, policy_cfg=policy.config)
        frames = []

        def hook(obs):
            obs["task"] = [j["prompt"]]  # <- the prompt override
            views = [obs[f"observation.images.{k}"][0] for k in ("image", "image2")]
            frames.append((torch.cat(views, dim=2).clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu())
            return env_pre(obs)

        set_seed(j["seed"])
        r = rollout(env, policy, hook, env_post, pre, post, seeds=[j["seed"]], max_episode_steps=j["max_steps"])
        write_video(str(out / f"{j['name']}.mp4"), torch.stack(frames).numpy(), j["video_fps"])
        print("RESULT", json.dumps({"name": j["name"], "scene_goal_reached": bool(r["success"].any()),
              "steps": len(frames), "sec": round(time.time() - t)}), flush=True)
    env.close()

if __name__ == "__main__":
    main()
