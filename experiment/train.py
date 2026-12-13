"""Matched SimbaV2 vs SimbaV2+RCRL (PRC) on OpenAI Gym v4 tasks, several seeds per process.

The gradient step is the official SimbaV2 `_update_simbav2_networks`
(github.com/DAVIAN-Robotics/SimbaV2 @ 86899c2), imported unmodified and vmapped over seeds.
RCRL (arXiv 2603.05066v4) is added around it:
  * 1024 fixed perturbation vectors per seed, sampled as in the paper's own code (Fig. 12)
  * reward recomputed from replayed components; psi drawn per transition (alpha = P(nominal) = 0.5)
  * one running reward normaliser per specification (App. E.1)
  * learnable unit-norm 32-d embedding per specification, trained only by the critic, also fed to
    the actor (App. E.1/E.2; details follow the same authors' BRC code)
  * acting and evaluation always use the nominal specification
"""
import argparse, functools, json, math, os, pickle, sys, time
from pathlib import Path

import flax.linen as nn
import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, os.environ.get("SIMBAV2_DIR", "/simbav2"))
from scale_rl.agents.jax_utils.network import Network  # noqa: E402
from scale_rl.agents.simbaV2 import simbaV2_agent as official  # noqa: E402
from scale_rl.agents.simbaV2.simbaV2_network import (  # noqa: E402
    SimbaV2Actor, SimbaV2DoubleCritic, SimbaV2Temperature)
from scale_rl.agents.simbaV2.simbaV2_update import l2normalize, l2normalize_network  # noqa: E402

EMB = 32
# ---------------------------------------------------------------- reward components


def components(env_name, env, action, info):
    """Signed nominal components; they sum to the environment reward (checked on every step)."""
    if env_name == "Humanoid-v4":
        return [info["reward_alive"], info["forward_reward"], info["reward_quadctrl"]]
    if env_name == "Ant-v4":
        return [info["reward_survive"], info["reward_forward"], info["reward_ctrl"]]
    if env_name == "HalfCheetah-v4":
        return [info["reward_run"], info["reward_ctrl"]]
    e = env.unwrapped  # Hopper-v4, Walker2d-v4: not in info, recomputed as in the paper's Fig. 12
    return [e.healthy_reward, e._forward_reward_weight * info["x_velocity"], -e.control_cost(action)]


def sample_perturbations(rng, k, n=1024, spread=4.0, kind="uniform"):
    """kind='uniform' is the code printed in the paper (Fig. 12). kind='loguniform' is what its text says."""
    if kind == "uniform":
        low, up = rng.uniform(1 / spread, 1, (n // 2, k)), rng.uniform(1, spread, (n // 2, k))
    else:
        s = math.log(spread)
        low, up = np.exp(rng.uniform(-s, 0, (n // 2, k))), np.exp(rng.uniform(0, s, (n // 2, k)))
    p = np.vstack([low, up])
    rng.shuffle(p)
    return p


# ---------------------------------------------------------------- conditioned networks
# Conditioned observation layout: [obs, stop_grad(embedding), spec index]. The actor reads
# [obs, embedding]; the critic ignores the copied embedding and looks up its own trainable one.
class CondActor(nn.Module):
    inner: dict

    @nn.compact
    def __call__(self, observations, temperature=1.0):
        return SimbaV2Actor(**self.inner)(observations[..., :-1], temperature)


class CondCritic(nn.Module):
    inner: dict
    n_spec: int

    @nn.compact
    def __call__(self, observations, actions):
        table = self.param("embedding", nn.linear.default_embed_init, (self.n_spec, EMB))
        e = l2normalize(table[observations[..., -1].astype(jnp.int32)], axis=-1)
        x = jnp.concatenate([observations[..., : -(EMB + 1)], e], axis=-1)
        return SimbaV2DoubleCritic(**self.inner)(x, actions)


def condition(critic, obs, spec):
    e = jax.lax.stop_gradient(l2normalize(critic.params["embedding"][spec], axis=-1))
    return jnp.concatenate([obs, e, spec[..., None].astype(jnp.float32)], axis=-1)


def build(obs_dim, act_dim, n_spec, steps, critic_width=512):
    """Same construction as the official `_init_simbav2_networks`, as a vmappable function of the seed."""
    freeze = lambda d: __import__("flax").core.freeze(d)
    ha, hc, cond = 128, critic_width, n_spec > 1
    a = dict(num_blocks=1, hidden_dim=ha, action_dim=act_dim, c_shift=3.0, scaler_init=math.sqrt(2 / ha),
             scaler_scale=math.sqrt(2 / ha), alpha_init=1 / 2, alpha_scale=1 / math.sqrt(ha))
    c = dict(num_blocks=2, hidden_dim=hc, c_shift=3.0, num_bins=101, min_v=-5.0, max_v=5.0,
             scaler_init=math.sqrt(2 / hc), scaler_scale=math.sqrt(2 / hc), alpha_init=1 / 3,
             alpha_scale=1 / math.sqrt(hc))
    actor_def = CondActor(freeze(a)) if cond else SimbaV2Actor(**a)
    critic_def = CondCritic(freeze(c), n_spec) if cond else SimbaV2DoubleCritic(**c)
    temp_def = SimbaV2Temperature(0.01)
    tx = lambda: optax.adam(optax.linear_schedule(1e-4, 5e-5, steps))
    txa, txc, txt = tx(), tx(), tx()
    fo, fa = jnp.zeros((1, obs_dim + (EMB + 1 if cond else 0))), jnp.zeros((1, act_dim))

    def init(seed):
        rng, ka, kc, kt = jax.random.split(jax.random.PRNGKey(seed), 4)
        actor = Network.create(actor_def, {"rngs": ka, "observations": fo}, txa)
        ci = {"rngs": kc, "observations": fo, "actions": fa}
        critic, target = Network.create(critic_def, ci, txc), Network.create(critic_def, ci, None)
        temp = Network.create(temp_def, {"rngs": kt}, txt)
        return rng, l2normalize_network(actor), l2normalize_network(critic), l2normalize_network(target), temp

    upd = functools.partial(
        official._update_simbav2_networks.__wrapped__, gamma=0.995, n_step=1, actor_bc_alpha=0.0,
        critic_use_cdq=True, critic_min_v=-5.0, critic_max_v=5.0, critic_num_bins=101, target_tau=0.005,
        temp_target_entropy=-0.5 * act_dim)
    act_raw = official._sample_simbav2_actions.__wrapped__

    def norm(x, mean, var):
        return (x - mean) / jnp.sqrt(var + 1e-8)

    def prep(critic, obs):  # nominal specification = index 0
        return condition(critic, obs, jnp.zeros(obs.shape[:-1], jnp.int32)) if cond else obs

    def act(state, obs, mean, var, temperature):
        rng, actor, critic, *_ = state
        rng, a_ = act_raw(rng, actor, prep(critic, norm(obs, mean, var)), temperature)
        return (rng, *state[1:]), a_

    def train_act(state, b, spec, bmean, bvar, obs, mean, var):
        rng, actor, critic, target, temp = state
        o, o2 = norm(b["observation"], bmean, bvar), norm(b["next_observation"], bmean, bvar)
        if cond:
            o, o2 = condition(critic, o, spec), condition(critic, o2, spec)
        *state, info = upd(rng, actor, critic, target, temp, {**b, "observation": o, "next_observation": o2})
        info = {k: v for k, v in info.items() if not isinstance(v, dict) and not k.startswith("_")}
        state, a_ = act(tuple(state), obs, mean, var, 1.0)
        return state, a_, info

    return (jax.jit(jax.vmap(init)), jax.jit(jax.vmap(act, (0, 0, 0, 0, None))), jax.jit(jax.vmap(train_act)))


# ---------------------------------------------------------------- host side
class RMS:
    """Official RunningMeanStd for one new sample per update, vectorised over seeds (and specifications)."""

    def __init__(self, shape):
        self.mean, self.var, self.count = np.zeros(shape), np.ones(shape), 1e-4

    def update(self, x):
        d, t = x - self.mean, self.count + 1
        self.mean = self.mean + d / t
        self.var = (self.var * self.count + d * d * self.count / t) / t
        self.count = t


def make_env(name):
    return gym.wrappers.RescaleAction(gym.make(name), -1.0, 1.0)


def run(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S, rcrl = len(a.seeds), a.method == "rcrl"
    envs = [make_env(a.env) for _ in a.seeds]
    ev = [[make_env(a.env) for _ in range(a.eval_episodes)] for _ in a.seeds]
    od, ad = envs[0].observation_space.shape[0], envs[0].action_space.shape[0]
    rngs = [np.random.default_rng(s) for s in a.seeds]
    obs = np.stack([e.reset(seed=int(s))[0] for e, s in zip(envs, a.seeds)])
    for i, s in enumerate(a.seeds):
        for j, e in enumerate(ev[i]):
            e.reset(seed=int(s) + 100_000 + j)
    K = 2 if a.env == "HalfCheetah-v4" else 3
    W = np.ones((S, 1, K))
    if rcrl:
        W = np.stack([np.vstack([np.ones((1, K)), sample_perturbations(r, K, kind=a.perturb)]) for r in rngs])
    n_spec = W.shape[1]
    init, act, train_act = build(od, ad, n_spec, a.steps, a.critic_width)
    state = init(jnp.asarray(a.seeds))
    cap = a.steps
    B = {"observation": np.empty((S, cap, od), np.float32), "next_observation": np.empty((S, cap, od), np.float32),
         "action": np.empty((S, cap, ad), np.float32), "terminated": np.empty((S, cap), np.float32),
         "comp": np.empty((S, cap, K), np.float32)}
    orms, G, Grms, Gmax = RMS((S, od)), np.zeros((S, n_spec)), RMS((S, n_spec)), np.zeros((S, n_spec))
    f32 = lambda x: np.asarray(x, np.float32)
    log = open(out / "metrics.jsonl", "w")

    def emit(**k):
        log.write(json.dumps(k) + "\n"); log.flush()
        if k["kind"] != "episode":
            print(json.dumps(k), flush=True)

    emit(kind="config", **vars(a), n_spec=n_spec, device=str(jax.devices()[0]), jax=jax.__version__,
         gymnasium=gym.__version__, obs_dim=od, act_dim=ad)

    def evaluate(step, tag="eval"):
        nonlocal state
        E = a.eval_episodes
        o = np.stack([[e.reset()[0] for e in es] for es in ev])
        R, L, alive = np.zeros((S, E)), np.zeros((S, E), int), np.ones((S, E), bool)
        m, v = f32(orms.mean), f32(orms.var)
        while alive.any():
            state, ac = act(state, f32(o), m[:, None], v[:, None], 0.0)
            ac = np.asarray(ac)
            for i, j in zip(*np.nonzero(alive)):
                o[i, j], r, te, tr, _ = ev[i][j].step(ac[i, j])
                R[i, j] += r; L[i, j] += 1; alive[i, j] = not (te or tr)
        emit(kind=tag, step=step, ret=R.mean(1).round(3).tolist(), length=L.mean(1).tolist(),
             episodes=R.round(2).tolist())

    evaluate(0)
    t0, done, r_nom, next_a, info, ep = time.time(), np.zeros(S, bool), None, None, {}, np.zeros(S)
    ix = np.arange(S)[:, None]
    for t in range(1, a.steps + 1):
        acts = next_a if next_a is not None else np.stack([e.action_space.sample() for e in envs]) \
            if t > 1 else np.stack([(e.action_space.seed(int(s)), e.action_space.sample())[1] for e, s in zip(envs, a.seeds)])
        i = t - 1
        B["observation"][:, i], B["action"][:, i] = obs, acts
        for s, e in enumerate(envs):
            o2, r, te, tr, inf = e.step(acts[s])
            low, high = e.unwrapped.action_space.low, e.unwrapped.action_space.high
            c = components(a.env, e, low + (np.clip(acts[s], -1, 1) + 1) / 2 * (high - low), inf)
            if abs(sum(c) - r) > 1e-4:
                raise RuntimeError(f"components {c} do not sum to reward {r}")
            B["comp"][s, i], B["terminated"][s, i], B["next_observation"][s, i] = c, te, o2
            done[s] = te or tr; ep[s] += r
            obs[s] = e.reset()[0] if done[s] else o2
            if done[s]:
                emit(kind="episode", step=t, seed=int(a.seeds[s]), ret=round(float(ep[s]), 2)); ep[s] = 0
        bm, bv, den = orms.mean, orms.var, np.maximum(np.sqrt(Grms.var + 1e-8), Gmax / 5.0)
        # the statistics the official wrappers update when the next action is sampled
        orms.update(obs)
        G = 0.995 * (1 - done[:, None]) * G + np.einsum("snk,sk->sn", W, B["comp"][:, i].astype(np.float64))
        Grms.update(G); Gmax = np.maximum(Gmax, np.abs(G))
        if t >= a.warmup:
            idx = np.stack([r.integers(0, t, a.batch) for r in rngs])
            b = {k: B[k][ix, idx] for k in ("observation", "action", "terminated", "next_observation")}
            spec = np.zeros((S, a.batch), np.int32)
            if rcrl:
                spec = np.stack([np.where(r.random(a.batch) < a.alpha, 0, r.integers(1, n_spec, a.batch)) for r in rngs]).astype(np.int32)
            b["reward"] = f32((W[ix, spec] * B["comp"][ix, idx]).sum(-1) / den[ix, spec])
            state, na, info = train_act(state, b, spec, f32(bm)[:, None], f32(bv)[:, None], f32(obs)[:, None],
                                        f32(orms.mean)[:, None], f32(orms.var)[:, None])
            next_a = np.asarray(na)[:, 0]
        if t % a.eval_every == 0 and t >= a.warmup:
            evaluate(t)
            emit(kind="train", step=t, hours=round((time.time() - t0) / 3600, 4), sps=round(t / (time.time() - t0), 1),
                 **{k: np.asarray(v).round(4).tolist() for k, v in info.items()})
        if t == a.bench:
            emit(kind="bench", step=t, sps=round(t / (time.time() - t0), 1)); return
    evaluate(a.steps, "final_reeval")  # independent re-evaluation of the same final policies
    pickle.dump(jax.device_get(dict(actor=state[1].params, obs_mean=orms.mean, obs_var=orms.var, perturbations=W,
                                    embedding=state[2].params.get("embedding"))), open(out / "final_policy.pkl", "wb"))
    emit(kind="done", step=a.steps, hours=round((time.time() - t0) / 3600, 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="Walker2d-v4"); p.add_argument("--method", choices=["simbav2", "rcrl"], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(0, 10000, 1000)))
    p.add_argument("--steps", type=int, default=1_000_000); p.add_argument("--batch", type=int, default=256)
    p.add_argument("--alpha", type=float, default=0.5); p.add_argument("--perturb", default="uniform")
    p.add_argument("--critic_width", type=int, default=512); p.add_argument("--warmup", type=int, default=5000)
    p.add_argument("--eval_every", type=int, default=50_000); p.add_argument("--eval_episodes", type=int, default=10)
    p.add_argument("--bench", type=int, default=0, help="stop after this many steps (speed test)")
    p.add_argument("--out", required=True)
    run(p.parse_args())
