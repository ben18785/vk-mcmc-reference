# vk-mcmc-reference

Reference posteriors, by NUTS (NumPyro) and WALNUTS (walnutpie), for a population viral-kinetics model with
four random effects per person and censored tests (`model.py`), on six simulated datasets (`data/`: 50, 100 and 300
people, two seeds each). These are the accuracy references for a comparison of inference methods; the datasets are
simulated, not real.

- `model.py`: the joint log density of (theta, eta), non-centred, in JAX.
- `run_chains.py`: restartable sampling: works within a time budget, checkpoints after every block of draws, and
  resumes from the checkpoint (needed for GitHub's 6-hour job limit).
- `summarize.py`: pools the runs of a dataset and checks the reference rule (split R-hat < 1.01, MCSE of every
  posterior sd < 2%, two independent runs agree with |z| < 4 on every sd).
- `.github/workflows/reference.yml`: one run per job; checkpoints are committed to the `results` branch and the job
  dispatches itself again until the run is complete.
- `tests/test_model.py`: the density equals the one used by the method being compared (stored values).

Environment: Python 3.12, `requirements.txt` (pinned); WALNUTS also needs `requirements-walnuts.txt` (Linux wheels).
