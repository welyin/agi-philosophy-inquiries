"""Exact success-budget extrema with two noncommuting early-cut references."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
Z = np.diag([1., -1.])
X = np.array([[0., 1.], [1., 0.]])


def early(x, t):
    result = np.zeros((4, 4))
    for ix, j in enumerate((1, -1)):
        rows = slice(2*ix, 2*ix+2)
        result[rows, rows] = (I + t*Z + j*x*X)/4
    return result


def modular(state):
    eig, vectors = np.linalg.eigh(state)
    assert min(eig) > 0
    return (vectors * (-np.log(eig))) @ vectors.T


def mean(state, observable):
    return float(np.trace(state @ observable))


def calculate():
    t, c = .6, .4
    v = math.sqrt(1-t*t)
    r = math.hypot(c,t)
    coefficient = c*math.atanh(r)/r
    chance = (1+c/v)/2
    base = early(c,t)
    thermal = early(0.,t)
    observable = modular(base)-modular(thermal)
    tags = np.kron(Z,X)
    assert abs(mean(base,tags)-c) < 1e-13
    assert np.linalg.norm(observable @ base-base @ observable) > .01
    rows = []
    for p in (.25,.75,.9,.99):
        lo = max(-v,(c-(1-p)*v)/p)
        hi = min(v,(c+(1-p)*v)/p)
        values = []
        filters = []
        for accepted_x in (hi,lo):
            accept_plus = p*(v+accepted_x)/(2*v*chance)
            accept_minus = p*(v-accepted_x)/(2*v*(1-chance))
            for probability in (accept_plus,accept_minus):
                assert -1e-13 <= probability <= 1+1e-13
            packet = chance * accept_plus * early(v,t) + (1-chance)*accept_minus*early(-v,t)
            accepted = packet/p
            np.testing.assert_allclose(accepted,early(accepted_x,t),atol=1e-13)
            assert np.linalg.eigvalsh(base-packet)[0] > -1e-13
            np.testing.assert_allclose(accepted.reshape(2,2,2,2).trace(axis1=0,axis2=2),
                                       (I+t*Z)/2,atol=1e-13)
            error = mean(accepted-base,observable)
            assert abs(error+coefficient*(accepted_x-c)) < 1e-13
            values.append(round(error,10))
            filters.append([round(accept_plus,10),round(accept_minus,10)])
        rows.append({"success_all_starts":p,"allowed_jX_interval":[round(lo,10),round(hi,10)],
                     "early_minus_late_modular_replacement_error_min_max":values,
                     "attaining_coin_probabilities_plus_minus_in_endpoint_order":filters})
    return {"round":2486,"thermal_polarization":t,"reference_jX":c,
            "absolute_transverse_pure_state_polarization":v,"initial_plus_history_probability":chance,
            "energy_preserving_signed_readout_to_modular_error_coefficient":round(coefficient,10),
            "success_budgets":rows,"full_ensemble_modular_error":0.}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.dumps(calculate(),indent=2)+"\n"
    path=HERE/"independent_results.json"
    if args.check:
        assert path.read_text(encoding="utf-8")==data
    else:
        path.write_text(data,encoding="utf-8")
    print("2486 independent",hashlib.sha256(data.encode()).hexdigest()[:12])
