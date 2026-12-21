"""Restartable NUTS (NumPyro) or WALNUTS (walnutpie) on the joint (theta, eta) posterior of model.py.

A run lives in OUT (results/<dataset>/<sampler>_run<R>/). Each call works until the time budget is used or the run is
complete, checkpointing after every block of draws, so it can be stopped at any point (e.g. GitHub's 6-hour job limit)
and resumed by calling it again with the same arguments. Kept per block: theta draws (chains x block x 9), sampler
statistics. Final state per chain (all of x), adaptation state, and progress in OUT/state.pkl and OUT/progress.json.

usage: run_chains.py DATA.json OUT SAMPLER RUN --chains 8 --warmup 2000 --draws 5000 --block 250 --budget 19800
"""
import argparse
import json
import os
import pickle
import time

import numpy as np

import jax
import jax.numpy as jnp

import model

p = argparse.ArgumentParser()
p.add_argument("data")
p.add_argument("out")
p.add_argument("sampler", choices=["nuts", "walnuts"])
p.add_argument("run", type=int)
p.add_argument("--chains", type=int, default=8)
p.add_argument("--warmup", type=int, default=2000)
p.add_argument("--draws", type=int, default=5000)
p.add_argument("--block", type=int, default=250)
p.add_argument("--target-accept", type=float, default=0.95)
p.add_argument("--max-tree-depth", type=int, default=12)
p.add_argument("--rewarmup", type=int, default=100, help="WALNUTS only: warm-up iterations when resuming")
p.add_argument("--budget", type=float, default=19800.0, help="seconds of work in this call")
a = p.parse_args()

t0 = time.time()
os.makedirs(a.out, exist_ok=True)
D = model.load(a.data)
f = jax.jit(model.logdensity_fn(D))
vg = jax.jit(jax.value_and_grad(model.logdensity_fn(D)))
pj, sj = os.path.join(a.out, "progress.json"), os.path.join(a.out, "state.pkl")
prog = json.load(open(pj)) if os.path.exists(pj) else dict(
    data=os.path.basename(a.data), sampler=a.sampler, run=a.run, chains=a.chains, warmup=a.warmup, draws=a.draws,
    block=a.block, target_accept=a.target_accept, max_tree_depth=a.max_tree_depth, draws_done=0, blocks=0,
    seconds=0.0, calls=0, warmup_seconds=None, done=False)
for k in ("chains", "warmup", "draws", "block", "sampler"):
    assert prog[k] == getattr(a, k), f"{k} differs from the run's checkpoint"
prog["calls"] += 1


def log(msg):
    print(f"[{time.time() - t0:7.0f} s] {msg}", flush=True)


def save_block(th, stats):
    b = prog["blocks"]
    np.savez_compressed(os.path.join(a.out, f"block_{b:04d}.npz"), theta=th, **stats)
    prog["blocks"] = b + 1
    prog["draws_done"] += th.shape[1]


def save_progress(state):
    pickle.dump(state, open(sj + ".tmp", "wb"))
    os.replace(sj + ".tmp", sj)
    prog["seconds"] += time.time() - save_progress.t
    save_progress.t = time.time()
    prog["done"] = prog["draws_done"] >= a.draws
    json.dump(prog, open(pj + ".tmp", "w"), indent=1)
    os.replace(pj + ".tmp", pj)


save_progress.t = time.time()
seed = 1000 * a.run + D["seed"] % 1000
log(f"{a.sampler} run {a.run} on {prog['data']} (dim {D['dim']}): {prog['draws_done']} of {a.draws} draws done")

if a.sampler == "nuts":
    from numpyro.infer import MCMC, NUTS

    kern = NUTS(potential_fn=lambda x: -f(x), target_accept_prob=a.target_accept, max_tree_depth=a.max_tree_depth)
    mc = MCMC(kern, num_warmup=a.warmup, num_samples=a.block, num_chains=a.chains, chain_method="vectorized",
              progress_bar=False)
    fields = ("diverging", "num_steps", "adapt_state.step_size")
    if os.path.exists(sj):
        mc.post_warmup_state = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(sj, "rb")))
    while not prog["done"] and time.time() - t0 < a.budget:
        if mc.post_warmup_state is None:
            init = model.initial_points(D, a.chains, np.random.default_rng(seed))
            mc.run(jax.random.PRNGKey(seed), init_params=jnp.asarray(init), extra_fields=fields)
        else:
            mc.run(mc.post_warmup_state.rng_key, init_params=mc.post_warmup_state.z, extra_fields=fields)
        x = np.asarray(mc.get_samples(group_by_chain=True))
        if prog["warmup_seconds"] is None:
            prog["warmup_seconds"] = time.time() - t0           # warm-up + first block, incl. compilation
        ex = mc.get_extra_fields(group_by_chain=True)
        st = dict(diverging=np.asarray(ex["diverging"]), num_steps=np.asarray(ex["num_steps"]),
                  step_size=np.asarray(ex["adapt_state.step_size"])[:, -1])
        mc.post_warmup_state = mc.last_state
        save_block(x[..., :9], st)
        save_progress(jax.device_get(mc.last_state))
        log(f"block {prog['blocks']}: {prog['draws_done']} draws, divergences {int(st['diverging'].sum())}, "
            f"mean leapfrogs {st['num_steps'].mean():.0f}, step sizes {np.round(st['step_size'], 4)}")
else:
    import walnutpie

    def lp(x):
        v, g = vg(jnp.asarray(x))
        return float(v), np.asarray(g)

    st0 = pickle.load(open(sj, "rb")) if os.path.exists(sj) else None
    while not prog["done"] and time.time() - t0 < a.budget:
        first = st0 is None
        kw = dict(inits=model.initial_points(D, a.chains, np.random.default_rng(seed)), min_warmup_iter=a.warmup,
                  max_warmup_iter=a.warmup) if first else dict(
            inits=st0["x"], init_inv_metric=st0["inv_metric"], step_size_init=float(np.median(st0["step_size"])),
            min_warmup_iter=a.rewarmup, max_warmup_iter=a.rewarmup)
        out = walnutpie.walnuts_pyfunc(lp, num_params=D["dim"], num_chains=a.chains,
                                       seed=seed + prog["blocks"], min_sampling_iter=a.block,
                                       max_sampling_iter=a.block, save_inv_metric=True, **kw)
        x = np.stack([np.asarray(o) for o in out])
        if first:
            prog["warmup_seconds"] = time.time() - t0
        st0 = dict(x=x[:, -1].copy(), inv_metric=np.stack([o.warmup.inv_metric for o in out]),
                   step_size=np.array([o.warmup.stepsize for o in out]))
        save_block(x[..., :9], dict(step_size=st0["step_size"]))
        save_progress(st0)
        log(f"block {prog['blocks']}: {prog['draws_done']} draws, step sizes {np.round(st0['step_size'], 4)}")

log("complete" if prog["done"] else "stopped at the time budget; call again to resume")
