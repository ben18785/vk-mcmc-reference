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
p.add_argument("--rewarmup", type=int, default=0,
               help="WALNUTS only: warm-up iterations when resuming (0: continue with the saved step size and metric)")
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
    block=a.block, target_accept=a.target_accept, max_tree_depth=a.max_tree_depth, draws_done=0, warmup_done=0, blocks=0,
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
    # NumPyro's NUTS kernel driven directly (as MCMC(chain_method="vectorized") does internally), so the state, which
    # carries the iteration count and the adaptation state, can be checkpointed during warm-up as well as sampling.
    # The warm-up schedule is NumPyro's, fixed by --warmup when the kernel is initialised.
    from numpyro.infer import NUTS

    kern = NUTS(potential_fn=lambda x: -f(x), target_accept_prob=a.target_accept, max_tree_depth=a.max_tree_depth)
    keys = jax.random.split(jax.random.PRNGKey(seed), a.chains)
    prog.setdefault("warmup_done", a.warmup if prog["blocks"] > 0 else 0)      # checkpoints written before warm-up
    if os.path.exists(sj):                                                     # was resumable
        saved = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(sj, "rb")))
        kern.init(keys, a.warmup, init_params=saved.z, model_args=(), model_kwargs={})
        state = saved
    else:
        init = model.initial_points(D, a.chains, np.random.default_rng(seed))
        state = kern.init(keys, a.warmup, init_params=jnp.asarray(init), model_args=(), model_kwargs={})

    def steps(s, n):
        def body(s, _):
            s = kern.sample(s, (), {})
            return s, (s.z[:, :9], s.diverging, s.num_steps, s.adapt_state.step_size)
        return jax.lax.scan(body, s, None, length=n)
    run_block = jax.jit(steps, static_argnums=1)

    while not prog["done"] and time.time() - t0 < a.budget:
        warm = prog["warmup_done"] < a.warmup
        n = min(a.block, a.warmup - prog["warmup_done"]) if warm else a.block
        state, (th, dv, ns, ss) = run_block(state, n)
        dv, ns, ss = np.asarray(dv).T, np.asarray(ns).T, np.asarray(ss)[-1]
        if warm:
            prog["warmup_done"] += n
            if prog["warmup_done"] >= a.warmup:
                prog["warmup_seconds"] = prog["seconds"] + time.time() - save_progress.t
        else:
            save_block(np.asarray(th).transpose(1, 0, 2), dict(diverging=dv, num_steps=ns, step_size=ss))
        save_progress(jax.device_get(state))
        log(f"{'warm-up' if warm else 'sampling'}: {prog['warmup_done']} warm-up, {prog['draws_done']} draws; "
            f"divergences {int(dv.sum())}, mean leapfrogs {ns.mean():.0f}, step sizes {np.round(ss, 4)}")
else:
    import walnutpie

    def lp(x):
        v, g = vg(jnp.asarray(x))
        return float(v), np.asarray(g)

    st0 = pickle.load(open(sj, "rb")) if os.path.exists(sj) else None
    # walnutpie 0.0.3 cannot be resumed reliably: with a re-warm-up it fails ("macro_time must be in (0, inf)"); without
    # one the reported step sizes jump between blocks (0.26, 0.005, 0.31, ...) and the sds differ from an uninterrupted
    # run by up to 17%. So a WALNUTS run is one call: --block must equal --draws.
    assert a.block == a.draws, "WALNUTS runs cannot be resumed reliably: use --block equal to --draws"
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
