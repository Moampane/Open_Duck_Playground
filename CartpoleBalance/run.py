import jax, functools, mediapy
from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from mujoco_playground import registry
from mujoco_playground.config import dm_control_suite_params

param_filename = "7.9mil_params"

env_name = "CartpoleBalance"
env = registry.load(env_name)
params = dm_control_suite_params.brax_ppo_config(env_name)

net = ppo_networks.make_ppo_networks(
    env.observation_size,
    env.action_size,
    preprocess_observations_fn=running_statistics.normalize if params.normalize_observations else lambda x, y: x 
)
policy = jax.jit(ppo_networks.make_inference_fn(net)(model.load_params(param_filename), deterministic=True))

state, rng, frames = jax.jit(env.reset)(jax.random.PRNGKey(0)), jax.random.PRNGKey(1), []
step = jax.jit(env.step)
for _ in range(6000):
    rng, key = jax.random.split(rng)
    action, _ = policy(state.obs, key)
    state = step(state, action)
    frames.append(state)
mediapy.write_video("cartpole.mp4", env.render(frames), fps=1.0 / env.dt)