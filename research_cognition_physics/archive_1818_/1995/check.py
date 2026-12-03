"""A finite remote preparation test on a local heat source and an independent screen."""
import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)


def projection(v):
    return np.outer(v, np.conjugate(v))


def h(x):
    return x * (1 - x) * (2*x - 1)


def record_from_remote_effects(effects, local_effect):
    """Born probabilities for two real ports on the paid second Bell pair."""
    phi = I.reshape(-1) / math.sqrt(2)
    weights, records = [], []
    for effect in effects:
        weights.append(phi @ np.kron(I, effect) @ phi)
        records.append(phi @ np.kron(local_effect, effect) @ phi)
    np.testing.assert_allclose(sum(effects), I, atol=1e-14)
    return np.array(weights), np.array(records)


def calculate():
    config = json.loads((HERE / "inputs.json").read_bytes())
    data = json.loads((HERE / config["thermal_readout"]).read_bytes())
    old = data["states"]["C"]["thermal_B_final_high_given_B2_0_1"]
    p0, p1 = [F(value).limit_denominator(112) for value in old]
    np.testing.assert_allclose(old, [float(p0),float(p1)],atol=1e-12,rtol=0)
    low, high = map(F, config["screen_click_if_heat_low_high"])
    b0, b1 = [low + (high-low)*p for p in (p0,p1)]
    eta = F(config["illustrative_cubic_coefficient"])

    def law(w):
        return (1-w)*b0 + w*b1 + eta*h(w)

    def source_fraction(w):
        return (1-w)*p0 + w*p1

    half = F(1,2)
    w = F(3,4)
    z = [projection(I[0]), projection(I[1])]
    # Compile the actual trine measurement from the single real local filter, X, and a blank flag.
    flag = np.diag([math.sqrt(2/3),0.])
    rest = np.diag([1/math.sqrt(3),1.])
    plus_minus = [np.array([1.,s])/math.sqrt(2) for s in (1,-1)]
    tri = [flag.T @ flag] + [rest.T @ projection(v) @ rest for v in plus_minus]
    effect = np.diag([float(b0),float(b1)])
    pz, rz = record_from_remote_effects(z,effect)
    pt, rt = record_from_remote_effects(tri,effect)
    np.testing.assert_allclose(pz,[.5,.5])
    np.testing.assert_allclose(pt,[1/3]*3)
    np.testing.assert_allclose(rt/pt,[float(b0),float(b0/4+3*b1/4),float(b0/4+3*b1/4)])
    np.testing.assert_allclose(sum(rt),sum(rz))
    for j in range(101):
        u = F(j,100)
        assert (law(u)+law(1-u))/2 == (b0+b1)/2
    trine_residual = (law(0)+2*law(w))/3 - (b0+b1)/2
    assert trine_residual == eta/16
    # Strict range bound for every pure-state occupation w in [0,1].
    assert float(min(b0,b1))-abs(eta)*math.sqrt(3)/18 > 0
    assert float(max(b0,b1))+abs(eta)*math.sqrt(3)/18 < 1
    # Universal extension when the variable-angle three-outcome instrument is available.
    for j in range(1,100):
        u = F(j,100)
        endpoint = 0 if u >= half else 1
        pair_mass = 1/(2*max(u,1-u))
        assert pair_mass*u + (1-pair_mass)*endpoint == half
        assert pair_mass*source_fraction(u)+(1-pair_mass)*source_fraction(endpoint)==(p0+p1)/2
    margin = float(abs(trine_residual)/2)
    n_min = math.ceil(2*math.log(4/config["significance_budget"])/margin**2)
    return {
        "endpoint_heat_high_fractions": list(map(str,(p0,p1))),
        "example_screen_endpoints": list(map(str,(b0,b1))),
        "trine_conditional_heat_high": str(source_fraction(w)),
        "trine_conditional_screen_click": str(b0/4+3*b1/4),
        "same_unsorted_screen_click": str((b0+b1)/2),
        "rival_unsorted_trine_minus_any_sharp_setting": str(trine_residual),
        "rival_equal_prior_remote_bit_success": str((1+abs(trine_residual))/2),
        "randomized_independent_trials_per_setting_zero_systematics": n_min,
        "extra_within_branch_variance_for_equal_X_means_example":
            str((b1-b0)**2/4),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(calculate(), indent=2)+"\n").encode()
    dst = HERE / "results.json"
    if args.check:
        if raw != dst.read_bytes():
            raise ValueError("remote source/readout results changed")
    else:
        dst.write_bytes(raw)
    print("1995",hashlib.sha256(raw).hexdigest()[:12])
