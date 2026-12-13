"""Check: our vmapped baseline == the official SimbaV2Agent (same seed, same batches, default config)."""
import math, sys, os
import gymnasium as gym, jax, jax.numpy as jnp, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from train import build
from scale_rl.agents.simbaV2.simbaV2_agent import SimbaV2Agent
import omegaconf
od, ad, N, steps = 17, 6, 32, 1_000_000
omegaconf.OmegaConf.register_new_resolver("eval", lambda s: eval(s, {"math": math}))
root = os.environ["SIMBAV2_DIR"]
cfg = omegaconf.OmegaConf.merge(omegaconf.OmegaConf.load(root + "/configs/online_rl.yaml"),
                                {"agent": omegaconf.OmegaConf.load(root + "/configs/agent/simbaV2.yaml"),
                                 "env": omegaconf.OmegaConf.load(root + "/configs/env/mujoco.yaml")})
cfg.seed = 1000
omegaconf.OmegaConf.resolve(cfg)
c = omegaconf.OmegaConf.to_container(cfg.agent); c.pop("agent_type")
print("official gamma", c["gamma"], "cdq", c["critic_use_cdq"], "lr steps", c["learning_rate_decay_step"])
box = lambda n: gym.spaces.Box(-1, 1, (1, n), np.float32)
off = SimbaV2Agent(box(od), box(ad), c)
init, act, ta = build(od, ad, 1, steps)
st = init(jnp.array([0, 1000])); r = np.random.default_rng(0)
f = lambda *s: r.normal(size=s).astype(np.float32)
for k in range(3):
    b = dict(observation=f(N, od), next_observation=f(N, od), action=np.tanh(f(N, ad)), reward=f(N), terminated=(r.random(N) < .1).astype(np.float32))
    o = f(1, od)
    off.update(k, {**{q: v.copy() for q, v in b.items()}})
    a1 = off.sample_actions(0, {"next_observation": o}, True)
    two = {q: np.stack([v, v]) for q, v in b.items()}; z, one = np.zeros((2, 1, od), np.float32), np.ones((2, 1, od), np.float32)
    st, a2, info = ta(st, two, np.zeros((2, N), np.int32), z, one, np.stack([o, o]), z, one)
    d = max(float(jnp.abs(x - y[1]).max()) for x, y in zip(jax.tree.leaves((off._actor.params, off._critic.params, off._target_critic.params)), jax.tree.leaves((st[1].params, st[2].params, st[3].params))))
    print(f"update {k}: max |param diff| {d:.2e}, max |action diff| {np.abs(a1 - np.asarray(a2)[1]).max():.2e}")
    assert d < 1e-4 and np.abs(a1 - np.asarray(a2)[1]).max() < 1e-3
print("PASS")
