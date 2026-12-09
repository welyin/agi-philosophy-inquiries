"""Reconstruct a general gauge-invariant two-site state from a blind clamp force and covariance."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def eigenvalues(n0, n1, coherence, double):
    one = np.array([[n0-double, coherence], [np.conj(coherence), n1-double]])
    return np.array([1-n0-n1+double, double, *np.linalg.eigvalsh(one)])


def entropy(probabilities):
    nonzero = probabilities[probabilities > 0]
    return -float(nonzero @ np.log(nonzero))


def calculate():
    result = json.loads((BASE/"results.json").read_bytes())
    slope = result["slope_at_zero"]
    forces = {key: result["sources"][key]["nominal_force"] for key in ("gaussian","correlated")}
    # Independent occupation/interference readings in the source model, with no force data.
    cfg = json.loads((BASE.parent/"2970"/"inputs.json").read_bytes())
    bond = json.loads((BASE.parent/"2970"/cfg["bond_reference"]).read_bytes())
    jump = math.sqrt(bond["single_bond_half_gap_at_l_over_a_0p9"]*bond["single_bond_half_gap_at_l_over_a_1p1"])
    k = math.pi*((np.arange(32768)+.5)/32768)
    left_temperature, right_temperature = cfg["warm_holdout_T"]
    el = -2*jump*np.cos(k)
    c01 = 0.5*np.mean(np.exp(1j*k)/(1+np.exp(el/left_temperature))
                       +np.exp(-1j*k)/(1+np.exp(el/right_temperature)))
    n0 = n1 = .5
    dg = n0*n1-abs(c01)**2
    # F is the signed clamp force, after any sorted one-body and empty-clamp backgrounds.
    d = (1-forces["correlated"]/slope)/4
    pg = eigenvalues(n0,n1,c01,dg)
    p = eigenvalues(n0,n1,c01,d)
    assert min(p)>0 and min(pg)>0
    relative = float(p @ np.log(p/pg))
    pinsker = 8*(d-dg)**2
    quadratic = .5*sum(1/pg)*(d-dg)**2
    assert abs((1-forces["gaussian"]/slope)/4-dg)<1e-10
    assert abs(relative-(entropy(pg)-entropy(p)))<2e-15
    assert 0 < pinsker < relative
    # Design tolerances, including setup/readout biases, in the same force and length units.
    force_error = .00325
    slope_error = .0002
    parity_abs_error = (force_error+abs(forces["correlated"]/slope)*slope_error)/(abs(slope)-slope_error)
    n_error, coherence_error = .0001,.0001
    delta_error = parity_abs_error/4+n_error**2+2*abs(c01)*coherence_error+coherence_error**2
    guaranteed = max(0.,abs(d-dg)-delta_error)
    assert guaranteed > .001
    # Even- and unrestricted three-site parity preparations agree on every two-site marginal.
    states = [np.full(8,1/8), np.array([1/4 if i.bit_count()%2==0 else 0. for i in range(8)])]
    for pair in [(0,1),(0,2),(1,2)]:
        for prob in states:
            pair_law = np.zeros(4)
            for bits, weight in enumerate(prob):
                pair_law[2*((bits>>pair[0])&1)+((bits>>pair[1])&1)] += weight
            assert np.array_equal(pair_law,np.full(4,1/4))
    return {"force_reconstructed_double":d, "gaussian_double_from_covariance":float(dg),
            "two_site_entropy_from_force":entropy(p), "two_site_gaussian_entropy":entropy(pg),
            "relative_entropy_nats":relative, "quadratic_prediction":float(quadratic),
            "pinsker_lower_bound":float(pinsker),
            "specified_readout_delta_double_error":float(delta_error),
            "finite_precision_lower_bound_nats":float(8*guaranteed**2),
            "three_site_entropy_gap_for_equal_two_site_marginals":entropy(states[0])-entropy(states[1])}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    flags=parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--write",action="store_true")
    flags.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=calculate()
    path=BASE/"entropy_from_force_results.json"
    if args.write:
        path.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    else:
        ref=json.loads(path.read_bytes())
        assert ref.keys()==values.keys()
        assert all(math.isclose(v,ref[k],rel_tol=1e-8,abs_tol=2e-14) for k,v in values.items())
        print("2971 two-site entropy and three-site information boundary verified.")
