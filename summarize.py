"""Pool the runs of one dataset and sampler, check the reference rule, write reference/<dataset>_<sampler>.json.

Rule (fixed before any run): max split R-hat < 1.01, max MCSE of the posterior sd < 2% of the sd, and the runs agree
(|z| < 4 on every sd, z = difference of the runs' sds over its MCSE). Written also: pooled mean, sd, covariance, and the
50% / 90% quantiles of the Mahalanobis distance of the pooled draws (the scoring regions), plus sampler statistics.
usage: summarize.py RESULTS_DIR DATASET SAMPLER [--rhat 1.01 --mcse 2 --z 4]
"""
import argparse
import glob
import json
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("results")
p.add_argument("dataset")
p.add_argument("sampler")
p.add_argument("--rhat", type=float, default=1.01)
p.add_argument("--mcse", type=float, default=2.0)
p.add_argument("--z", type=float, default=4.0)
a = p.parse_args()


def ess(x):
    """Effective sample size of x (chains, n) by Geyer's initial monotone sequence on the pooled autocorrelation."""
    c, n = x.shape
    xc = x - x.mean(1, keepdims=True)
    f = np.fft.rfft(xc, 2 * n, axis=1)
    ac = np.fft.irfft(f * np.conj(f), axis=1)[:, :n].mean(0) / n
    var = x.var(ddof=1) if c * n > 1 else 1.0
    rho = 1 - (x.var(1, ddof=1).mean() - ac) / var
    rho[0] = 1.0
    s, k = 0.0, 0
    prev = np.inf
    while 2 * k + 1 < n:
        pr = rho[2 * k] + rho[2 * k + 1]
        if pr <= 0:
            break
        pr = min(pr, prev)
        s += pr
        prev = pr
        k += 1
    return c * n / max(2 * s - 1, 1e-12)


def split_rhat(x):
    c, n = x.shape
    h = n // 2
    y = np.concatenate([x[:, :h], x[:, h:2 * h]])
    W = y.var(1, ddof=1).mean()
    B = h * y.mean(1).var(ddof=1)
    return float(np.sqrt(((h - 1) / h * W + B / h) / W))


def load_run(d):
    fs = sorted(glob.glob(os.path.join(d, "block_*.npz")))
    if not fs:
        return None
    Z = [np.load(f) for f in fs]
    th = np.concatenate([z["theta"] for z in Z], 1)
    st = {k: np.concatenate([z[k] for z in Z], -1 if k == "step_size" else 1) for k in Z[0].files if k != "theta"}
    return th, st, json.load(open(os.path.join(d, "progress.json")))


runs = []
for d in sorted(glob.glob(os.path.join(a.results, a.dataset, f"{a.sampler}_run*"))):
    r = load_run(d)
    if r is not None:
        runs.append(r)
assert runs, "no draws"
n = min(r[0].shape[1] for r in runs)
TH = [r[0][:, :n] for r in runs]
allc = np.concatenate(TH)                                                     # (chains, n, 9)
x = allc.reshape(-1, 9)
mu, sd, cov = x.mean(0), x.std(0), np.cov(x.T)
rh = [split_rhat(allc[..., j]) for j in range(9)]
es = [ess(allc[..., j]) for j in range(9)]
esq = [ess((allc[..., j] - mu[j]) ** 2) for j in range(9)]
mcse_sd = np.array([np.std((x[:, j] - mu[j]) ** 2) / np.sqrt(esq[j]) / (2 * sd[j]) for j in range(9)])
run_sd, run_mcse = [], []
for t in TH:
    y = t.reshape(-1, 9)
    m, s = y.mean(0), y.std(0)
    run_sd.append(s)
    run_mcse.append(np.array([np.std((y[:, j] - m[j]) ** 2) / np.sqrt(ess((t[..., j] - m[j]) ** 2)) / (2 * s[j])
                              for j in range(9)]))
z = ((run_sd[0] - run_sd[1]) / np.sqrt(run_mcse[0] ** 2 + run_mcse[1] ** 2)).tolist() if len(TH) > 1 else None
Ci = np.linalg.inv(cov)
dist = np.einsum('ni,ij,nj->n', x - mu, Ci, x - mu)
ok = bool(max(rh) < a.rhat and 100 * (mcse_sd / sd).max() < a.mcse and z is not None and max(map(abs, z)) < a.z)
out = dict(dataset=a.dataset, sampler=a.sampler, runs=len(TH), draws_per_chain=n, chains=int(allc.shape[0]),
           accepted=ok, rhat=rh, ess=es, mcse_sd_pct=(100 * mcse_sd / sd).tolist(), z=z, mean=mu.tolist(),
           sd=sd.tolist(), cov=cov.tolist(), maha_levels=[float(np.quantile(dist, 0.5)), float(np.quantile(dist, 0.9))],
           seconds=[r[2]["seconds"] for r in runs], warmup_seconds=[r[2]["warmup_seconds"] for r in runs])
for k in ("diverging", "num_steps"):
    if k in runs[0][1]:
        out[k] = [float(r[1][k].sum() if k == "diverging" else r[1][k].mean()) for r in runs]
os.makedirs("reference", exist_ok=True)
json.dump(out, open(f"reference/{a.dataset}_{a.sampler}.json", "w"), indent=1)
print(f"{a.dataset} {a.sampler}: accepted {ok}; max R-hat {max(rh):.4f}, min ESS {min(es):.0f}, max MCSE(sd) "
      f"{100 * (mcse_sd / sd).max():.2f}%, max |z| {max(map(abs, z)) if z else float('nan'):.2f}; "
      f"divergences {out.get('diverging')}")
