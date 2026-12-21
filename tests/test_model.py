"""The joint log density here equals the one the method's repository uses (values written there, tests/check_values.json)."""
import json
import os

import numpy as np

import model

H = os.path.dirname(__file__)


def test_matches_method_repo():
    V = json.load(open(os.path.join(H, "check_values.json")))
    for name, v in V.items():
        f = model.logdensity_fn(model.load(os.path.join(H, "..", "data", name)))
        got = np.array([float(f(np.asarray(x))) for x in v["x"]])
        assert np.allclose(got, v["lp"], rtol=0, atol=1e-8), name


if __name__ == "__main__":
    test_matches_method_repo()
    print("model matches")
