from mujoco_playground import registry, wrapper
from mujoco_playground.config import dm_control_suite_params
from brax.training.agents.ppo import train as ppo
from brax.io import model
import functools
import time

start = time.time()
env_name = "CartpoleBalance"
env = registry.load(env_name)
params = dm_control_suite_params.brax_ppo_config(env_name)
params.num_timesteps = 7_000_000
params.num_evals = 1

# def progress(step, metrics):
#     print(step, metrics["eval/episode_reward"])

def progress(step, metrics):
    pct = 100 * step / params["num_timesteps"]
    elapsed = time.time() - start
    print(f"{step:>10} ({pct:5.1f}%)    reward: {metrics['eval/episode_reward']:7.1f}   time:   {elapsed:6.0f}s")

train_fn = functools.partial(ppo.train, **params, progress_fn=progress)
make_policy, policy_params, _ = train_fn(environment=env, wrap_env_fn=wrapper.wrap_for_brax_training)

model.save_params("cartpole_params", policy_params)
print("Save policy to cartpole_params")