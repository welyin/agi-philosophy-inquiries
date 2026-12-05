"""Read two separated dual-rail clocks by local resonant beam splitters."""
import argparse
import json
from math import cos, pi, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def clock(p, visibility, phase):
    # Within each pair, ordering (A,B) is 00, 01, 10, 11.
    v = np.array([0, sqrt(1-p), np.exp(1j*phase)*sqrt(p), 0])
    pure = np.outer(v, v.conj())
    return visibility*pure + (1-visibility)*np.diag(np.diag(pure))


def stations(first, second):
    return np.kron(first,second).reshape([2]*8).transpose(
        0,2,1,3,4,6,5,7).reshape(16,16)


def local_twirl(matrix):
    n = np.array([(i//4).bit_count() for i in range(16)])
    m = np.array([(i%4).bit_count() for i in range(16)])
    return matrix * (n[:,None]==n) * (m[:,None]==m)


def split_data(matrix):
    u = np.eye(4)
    u[1:3,1:3] = np.array([[1,1],[-1,1]])/sqrt(2)
    readout = np.kron(u,u)
    counts = np.diag(readout @ matrix @ readout.T).real.reshape(4,4)
    good = counts[1:3,1:3]
    return good.sum(), good[0,0]+good[1,1]-good[0,1]-good[1,0]


def run():
    p = 0.25
    v = cos(pi/4)**2
    source, reference = clock(p,v,0),clock(p,v,0)
    zero = stations(source,reference)
    flip = stations(clock(p,v,pi),reference)
    delta = local_twirl(zero-flip)
    best = 0.5+np.abs(np.linalg.eigvalsh(delta)).sum()/4
    n_ok, x_zero = split_data(zero)
    _, x_pi = split_data(flip)
    assert np.isclose(best,0.5+(x_zero-x_pi)/4)
    assert np.isclose(best,0.5+p*(1-p)*v*v)
    before_msg = np.trace(delta.reshape(4,4,4,4),axis1=0,axis2=2)
    assert np.allclose(before_msg,0)
    # Common hidden pi frame flips versus two independent blinded frame flips.
    both = (zero+stations(clock(p,v,pi),clock(p,v,pi)))/2
    indep = stations(clock(p,0,0),clock(p,0,0))
    assert np.allclose(split_data(both),split_data(zero))
    _, x_independent = split_data(indep)
    assert np.isclose(x_independent,0)
    # Record-assisted selection of the two all-zero histories changes the
    # conditional visibility, but not the optimal success on the full denominator.
    blank = 1-p+p*v*v
    conditional = 0.5+p*(1-p)*v*v/blank**2
    assert np.isclose(blank**2*conditional+(1-blank**2)*0.5,best)
    results = dict(conditional_local_one_each=n_ok, signed_parity_zero=x_zero,
                   signed_parity_pi=x_pi, best_guess_before_remote_bit=0.5,
                   best_guess_after_remote_bit=best, accepted_guess_after_both_blank=conditional,
                   shared_hidden_phase_signed_parity=split_data(both)[1],
                   independent_hidden_phase_signed_parity=x_independent)
    return {key:round(float(x),10) for key,x in results.items()}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    if args.check:
        assert result == json.loads((HERE/"independent_results.json").read_bytes())
        print("Distributed fixed-energy clock comparison, causal deadline and common-frame control verified")
    else:
        print(json.dumps(result,indent=2))
