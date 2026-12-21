"""Population viral-kinetics model with censored tests: joint log density of (theta, eta), in JAX.

Person i has log10 viral load, in days t since symptom onset,
    log10 V_i(t) = v_i + [log(g_i + d_i) - log(d_i exp(-g_i s) + g_i exp(d_i s))] / ln 10,   s = t - tp_i,
peaking at v_i at t = tp_i, rising at rate g_i and falling at rate d_i. A test gives log10 V_i(t) + sigma * eps
when that is >= LOD; otherwise only "negative" is recorded (censored).
Non-centred person effects: (tp_i, v_i, log g_i, log d_i) = mu + s * eta_i, eta_i ~ N(0, I_4).
theta = (mu tp, log s tp, mu v, log s v, mu log g, log s log g, mu log d, log s log d, log sigma), prior N(PM, PS^2 I).
The flat parameter vector is x = (theta (9), eta (n_people * 4)).
"""
import json

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import log_ndtr

jax.config.update("jax_enable_x64", True)

P = 4
MU, LS = np.array([0, 2, 4, 6]), np.array([1, 3, 5, 7])
LN10 = float(np.log(10.0))
L2PI = float(np.log(2 * np.pi))


def load(path):
    d = json.load(open(path))
    out = {k: np.asarray(d[k], float) for k in ("T", "Y")}
    out.update(C=np.asarray(d["C"], bool), Mk=np.asarray(d["Mk"], bool), PM=np.asarray(d["prior_mean"], float),
               PS=float(d["prior_sd"]), names=d["names"], n_people=int(d["n_people"]), seed=int(d["seed"]))
    out["dim"] = 9 + P * out["n_people"]
    return out


def logdensity_fn(d):
    """x (dim,) -> joint log density (up to a constant)."""
    T, Y, C, Mk, PM, PS = (jnp.asarray(d[k]) for k in ("T", "Y", "C", "Mk", "PM", "PS"))
    NS = d["n_people"]

    def f(x):
        th, eta = x[:9], x[9:].reshape(NS, P)
        phi = th[MU] + jnp.exp(th[LS]) * eta
        tp, v, lg, ld = (phi[:, k][:, None] for k in range(4))
        g, dd = jnp.exp(lg), jnp.exp(ld)
        s = T - tp
        m = v + (jnp.log(g + dd) - jnp.logaddexp(ld - g * s, lg + dd * s)) / LN10
        sg = jnp.exp(th[8])
        z = (Y - m) / sg
        ll = jnp.where(C, log_ndtr(z), -0.5 * z * z - th[8] - 0.5 * L2PI)
        return (-0.5 * jnp.sum(((th - PM) / PS) ** 2) + jnp.sum(jnp.where(Mk, ll, 0.0))
                - 0.5 * jnp.sum(eta * eta))
    return f


def initial_points(d, n, rng):
    """Dispersed starts: theta = prior mean + 0.5 N(0, I), eta = 0.5 N(0, I)."""
    th = d["PM"] + 0.5 * rng.standard_normal((n, 9))
    return np.concatenate([th, 0.5 * rng.standard_normal((n, d["dim"] - 9))], 1)
