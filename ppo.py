import os
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.75"
os.environ["XLA_FLAGS"] = "--xla_gpu_enable_command_buffer="

import argparse
import pickle
import time
import csv
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import NamedTuple, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from mujoco_playground import registry, wrapper

import functools

@dataclass
class Config:
    env_name: str = "CartpoleBalance"
    task: str = "flat_terrain"
    total_timesteps: int = 10_000_000
    num_envs: int = 2048
    unroll_length: int = 30
    num_minibatches: int = 32
    update_epochs: int = 8
    learning_rate: float = 1e-3
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 1e-2
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0 # Upper limit on the total size of the gradient for one update
    reward_scaling: float = 1.0
    episode_length: int = 1000
    # actor_hidden: Sequence[int] = (64, 64)
    actor_hidden: Sequence[int] = (256, 256)
    critic_hidden: Sequence[int] = (256, 256)
    init_log_std: float = -0.5
    eval_every: int = 10
    num_eval_envs: int = 128
    seed: int = 0

def make_env(cfg):
    if cfg.env_name == "OpenDuckJoystick":
        from playground.open_duck_mini_v2 import joystick
        return joystick.Joystick(task=cfg.task)
    return registry.load(cfg.env_name)

def make_randomizer(cfg):
    if cfg.env_name == "OpenDuckJoystick":
        from playground.common import randomize
        return randomize.domain_randomize
    return None

def actor_obs(obs):
    return obs["state"] if isinstance(obs, Mapping) else obs

def critic_obs(obs):
    if isinstance(obs, Mapping):
        return obs.get("privileged_state", obs["state"])
    return obs

def init_normalizer(obs):
    return {
        "mean": jax.tree_util.tree_map(jnp.zeros_like, obs),
        "var": jax.tree_util.tree_map(jnp.ones_like, obs),
        "count": jnp.array(1e-4),
    }

def update_normalizer(stats, batch):
    n = jax.tree_util.tree_leaves(batch)[0].shape[0]
    total = stats["count"] + n

    def combine(mean, var, x):
        b_mean, b_var = x.mean(0), x.var(0)
        delta = b_mean - mean
        new_mean = mean + delta * n / total
        m2 = var * stats["count"] + b_var * n + delta**2 * stats["count"] * n / total
        return new_mean, m2 / total

    pairs = jax.tree_util.tree_map(combine, stats["mean"], stats["var"], batch)
    is_pair = lambda x: isinstance(x, tuple)
    mean = jax.tree_util.tree_map(lambda p: p[0], pairs, is_leaf=is_pair)
    var = jax.tree_util.tree_map(lambda p: p[1], pairs, is_leaf=is_pair)
    return {"mean": mean, "var": var, "count": total}

def normalize(obs, stats):
    return jax.tree_util.tree_map(
        lambda o, m, v: jnp.clip((o - m) / jnp.sqrt(v + 1e-8), -10.0, 10.0),
        obs, stats["mean"], stats["var"],
    )

class MLP(nn.Module):
    hidden: Sequence[int]
    out: int
    out_scale: float = 1.0

    @nn.compact
    def __call__(self, x):
        for h in self.hidden:
            x = nn.swish(nn.Dense(h)(x))
        return nn.Dense(self.out, kernel_init=nn.initializers.orthogonal(self.out_scale))(x)

def make_networks(cfg, act_size):
    actor = MLP(tuple(cfg.actor_hidden), act_size, out_scale=0.01) # out_scale only used when the weights are first created
    critic = MLP(tuple(cfg.critic_hidden), 1, out_scale=1.0)

    def policy(params, obs):
        mean = actor.apply(params["actor"], actor_obs(obs))
        return mean, params["log_std"]

    def value(params, obs):
        return critic.apply(params["critic"], critic_obs(obs)).squeeze(-1)

    def init(key, obs):
        k1, k2 = jax.random.split(key)
        return {
            "actor": actor.init(k1, actor_obs(obs)),
            "critic": critic.init(k2, critic_obs(obs)),
            "log_std": jnp.full((act_size,), cfg.init_log_std),
        }

    return init, policy, value

def gaussian_logp(a, mean, log_std):
    return jnp.sum(
        -0.5 * ((a - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi),
        axis=-1,
    )

class Transition(NamedTuple):
    obs: jnp.ndarray
    raw_obs: jnp.ndarray
    action: jnp.ndarray
    logp: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray
    truncation: jnp.ndarray

def compute_gae(traj, last_value, gamma, lam):
    next_values = jnp.concatenate([traj.value[1:], last_value[None]], axis=0)
    termination = traj.done * (1.0 - traj.truncation)
    deltas = traj.reward + gamma * (1.0 - termination) * next_values - traj.value
    deltas = deltas * (1.0 - traj.truncation)

    def backward(adv_next, x):
        delta, done = x
        adv = delta + gamma * lam * (1.0 - done) * adv_next
        return adv, adv

    _, adv = jax.lax.scan(backward, jnp.zeros_like(last_value), (deltas, traj.done), reverse=True)
    return adv, adv + traj.value    # adv + traj.value = target value

CSV_FIELDS = ["step", "iteration", "eval_reward", "pg_loss", "v_loss", "entropy",
              "approx_kl", "clip_frac", "time_s"]

def save_pickle(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(jax.device_get(obj), f)
    os.replace(tmp, path)

def save_policy(path, params, norm, cfg):
    save_pickle(path, {"params": params, "norm": norm, "config": asdict(cfg)})

DUCK_CONFIG = dict(
    num_envs=8192,
    unroll_length=20,
    num_minibatches=32,
    update_epochs=4,
    learning_rate=3e-4,
    gamma=0.97,
    ent_coef=5e-3,
    actor_hidden=(512, 256, 128),
    critic_hidden=(512, 256, 128),
    total_timesteps=150_000_000,
    eval_every=50,
)

def train(cfg):
    key = jax.random.PRNGKey(cfg.seed)
    key, k_env, k_init, k_obs, k_rand = jax.random.split(key, 5)

    raw_env = make_env(cfg)
    eval_env = make_env(cfg)
    randomizer = make_randomizer(cfg)
    if randomizer is not None:
        randomizer = functools.partial(randomizer, rng=jax.random.split(k_rand, cfg.num_envs))
    train_env = wrapper.wrap_for_brax_training(
        raw_env, episode_length=cfg.episode_length, action_repeat=1, randomization_fn=randomizer
    )

    steps_per_iter = cfg.num_envs * cfg.unroll_length

    assert steps_per_iter % cfg.num_minibatches == 0, "batch must split evenly into minibatches"
    num_iters = max(1, cfg.total_timesteps // steps_per_iter)

    obs0 = eval_env.reset(k_obs).obs
    init_params, policy, value = make_networks(cfg, eval_env.action_size)
    params = init_params(k_init, obs0)
    norm = init_normalizer(obs0)
    opt = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.learning_rate))
    opt_state = opt.init(params)
    env_state = train_env.reset(jax.random.split(k_env, cfg.num_envs))

    def loss_fn(params, mb):
        mean, log_std = policy(params, mb["obs"])
        logp = gaussian_logp(mb["action"], mean, log_std)
        ratio = jnp.exp(logp - mb["logp"])
        adv = (mb["adv"] - mb["adv"].mean()) / (mb["adv"].std() + 1e-8) # advantage normalization

        pg_loss = -jnp.mean(
            jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv)
        )
        v_loss = 0.5 * jnp.mean((value(params, mb["obs"]) - mb["ret"]) ** 2)
        entropy = jnp.sum(log_std + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
        loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy

        metrics = {
            "pg_loss": pg_loss,
            "v_loss": v_loss,
            "entropy": entropy,
            "approx_kl": jnp.mean((ratio - 1) - jnp.log(ratio)),
            "clip_frac": jnp.mean(jnp.abs(ratio - 1) > cfg.clip_eps),
        }
        return loss, metrics

    @jax.jit
    def train_iteration(params, opt_state, env_state, norm, key):
        def env_step(carry, _):
            env_state, key = carry
            key, k = jax.random.split(key)
            obs = normalize(env_state.obs, norm)
            mean, log_std = policy(params, obs)
            action = mean + jnp.exp(log_std) * jax.random.normal(k, mean.shape)
            next_state = train_env.step(env_state, jnp.clip(action, -1.0, 1.0))
            tr = Transition(
                obs=obs,
                raw_obs=env_state.obs,
                action=action,
                logp=gaussian_logp(action, mean, log_std),
                value=value(params, obs),
                reward=next_state.reward * cfg.reward_scaling,
                done=next_state.done,
                truncation=next_state.info["truncation"],
            )
            return (next_state, key), tr

        (env_state, key), traj = jax.lax.scan(
            env_step, (env_state, key), None, length=cfg.unroll_length
        )

        last_value = value(params, normalize(env_state.obs, norm))
        adv, ret = compute_gae(traj, last_value, cfg.gamma, cfg.gae_lambda)

        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        batch = {
            "obs": jax.tree_util.tree_map(flat, traj.obs),
            "action": flat(traj.action),
            "logp": flat(traj.logp),
            "adv": flat(adv),
            "ret": flat(ret),
        }
        norm = update_normalizer(norm, jax.tree_util.tree_map(flat, traj.raw_obs))

        def epoch(carry, _):
            params, opt_state, key = carry
            key, k = jax.random.split(key)
            perm = jax.random.permutation(k, steps_per_iter)
            mbs = jax.tree_util.tree_map(
                lambda x: x[perm].reshape((cfg.num_minibatches, -1) + x.shape[1:]), batch
            )

            def mb_step(carry, mb):
                params, opt_state = carry
                (_, m), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, mb)   # m = metrics
                updates, opt_state = opt.update(grads, opt_state, params)
                return (optax.apply_updates(params, updates), opt_state), m
            
            (params, opt_state), m = jax.lax.scan(mb_step, (params, opt_state), mbs)
            return (params, opt_state, key), m

        (params, opt_state, key), metrics = jax.lax.scan(
            epoch, (params, opt_state, key), None, length=cfg.update_epochs
        )
        metrics = jax.tree_util.tree_map(jnp.mean, metrics)
        return params, opt_state, env_state, norm, key, metrics

    @jax.jit
    def evaluate(params, norm, key):
        state = jax.vmap(eval_env.reset)(jax.random.split(key, cfg.num_eval_envs))

        def step(carry, _):
            state, ret, alive = carry
            mean, _ = policy(params, normalize(state.obs, norm))
            state = jax.vmap(eval_env.step)(state, jnp.clip(mean, -1.0, 1.0))
            ret = ret + state.reward * alive
            alive = alive * (1.0 - state.done)
            return (state, ret, alive), None

        zeros = jnp.zeros(cfg.num_eval_envs)
        (_, ret, _), _ = jax.lax.scan(
            step, (state, zeros, jnp.ones_like(zeros)), None, length=cfg.episode_length
        )
        return ret.mean()

    run_dir = os.path.join("ppo_scratch_checkpoints",
                           f"{cfg.env_name}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "metrics.csv"), "w", newline="") as f:
                    csv.writer(f).writerow(CSV_FIELDS)
    best_reward = -float("inf")

    print(f"{cfg.env_name}: {num_iters} iterations x {steps_per_iter:,} steps")
    start = time.time()
    for it in range(num_iters):
        params, opt_state, env_state, norm, key, metrics = train_iteration(
            params, opt_state, env_state, norm, key
        )
        if it % cfg.eval_every == 0 or it == num_iters - 1:
            key, k = jax.random.split(key)
            reward = float(evaluate(params, norm, k))
            m = {name: float(val) for name, val in metrics.items()}
            step = (it + 1) * steps_per_iter
            elapsed = time.time() - start
            print(
                f"step {step:>11,} | eval reward {reward:8.1f} | "
                f"v_loss {m['v_loss']:8.3f} | entropy {m['entropy']:6.3f} | "
                f"kl {m['approx_kl']:.4f} | clip {m['clip_frac']:.3f} | "
                f"{elapsed:6.0f}s"
            )

            with open(os.path.join(run_dir, "metrics.csv"), "a", newline="") as f:
                csv.writer(f).writerow([step, it, reward, m["pg_loss"], m["v_loss"],
                                        m["entropy"], m["approx_kl"], m["clip_frac"],
                                        round(elapsed, 1)])

            save_policy(os.path.join(run_dir, f"step{step:011d}.pkl"), params, norm, cfg)
            save_policy(os.path.join(run_dir, f"latest.pkl"), params, norm, cfg)
            if reward > best_reward:
                best_reward = reward
                save_policy(os.path.join(run_dir, f"best.pkl"), params, norm, cfg)

    # path = f"{cfg.env_name}_ppo.pkl"
    # with open(path, "wb") as f:
    #     pickle.dump({"params": jax.device_get(params), "norm": jax.device_get(norm),
    #                  "config": asdict(cfg)}, f)
    # print(f"Saved policy to {path}")

def render(path, steps = 2000, out = "rollout.mp4"):
    import mediapy

    with open(path, "rb") as f:
        saved = pickle.load(f)
    cfg = Config(**saved["config"])
    env = make_env(cfg)
    _, policy, _ = make_networks(cfg, env.action_size)

    @jax.jit
    def act(obs):
        mean, _ = policy(saved["params"], normalize(obs, saved["norm"]))
        return jnp.clip(mean, -1.0, 1.0)

    step = jax.jit(env.step)
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    states = [state]
    for _ in range(steps):
        state = step(state, act(state.obs))
        states.append(state)
    mediapy.write_video(out, env.render(states), fps=1.0 / env.dt)
    print(f"Wrote {out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default=Config.env_name)
    parser.add_argument("--task", default=Config.task)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--render", metavar="PKL", help="render a saved policy instead of training")
    args = parser.parse_args()

    if args.render:
        render(args.render)
    else:
        overrides = DUCK_CONFIG.copy() if args.env == "OpenDuckJoystick" else {}
        if args.timesteps is not None:
            overrides["total_timesteps"] = args.timesteps
        train(Config(env_name=args.env, task=args.task, **overrides))