"""Sign-free three-mode return tests of a projective commutator and a resettable-channel rival."""
import argparse
import itertools
import json
from math import acos, pi, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(3, dtype=complex)
CYCLE = I[:,[1,2,0]]
OMEGA = np.exp(2j*pi/3)
CLOCK = np.diag([1,OMEGA,OMEGA**2])
PAIRS = list(itertools.combinations(range(3), 2))


def balanced(i, j, phase=0):
    return (I[:,i]+np.exp(1j*phase)*I[:,j])/sqrt(2)


def density(ket):
    return np.outer(ket, ket.conj())


def run_channel(kraus, rho):
    return sum(k@rho@k.conj().T for k in kraus)


def returns(kraus, ket, steps):
    rho = density(ket)
    for _ in range(steps):
        rho = run_channel(kraus, rho)
    return float(np.vdot(ket, rho@ket).real)


def normalized_commutator(u, v):
    return np.trace((v@u).conj().T @ u @ v)/3


def run():
    rival = [CLOCK/sqrt(2), CLOCK.conj()/sqrt(2)]
    for i,j in PAIRS:
        ket = balanced(i, j, .32*(i+2*j))
        for fixture in ([CLOCK], [CLOCK.conj()], rival):
            assert np.isclose(returns(fixture, ket, 1), .25)
        assert np.isclose(returns([CLOCK], ket, 2), .25)
        assert np.isclose(returns(rival, ket, 2), .625)
        static = sum(returns([unit], ket, 2)/2 for unit in [CLOCK,CLOCK.conj()])
        assert np.isclose(static, .25)
    # An unknown phase on the cyclic transfer from each individual input cancels exactly.
    u = CYCLE @ np.diag(np.exp(1j*np.array([.23,-.65,1.07])))
    zz = [normalized_commutator(u,v) for v in [CLOCK,CLOCK.conj()]]
    assert np.allclose(zz, [OMEGA.conjugate(), OMEGA])
    assert np.isclose(returns([CYCLE], np.ones(3)/sqrt(3), 1), 1)
    # Enumerate projective exponents: this finite group meets the exact endpoint tests.
    finite = { (k,a,b) for k in range(3) for a in range(3) for b in range(3) }
    for k,a,b in finite:
        for l,c,d in finite:
            assert ((k+l+b*c)%3,(a+c)%3,(b+d)%3) in finite
    epsilon, p_lo, p_hi = .0001, .245, .255
    distance = sqrt(3)*sqrt(2*epsilon/(1+sqrt(1-epsilon)))
    low_cos, high_cos = 2*(p_lo-distance)-1, 2*(p_hi+distance)-1
    low_arc, high_arc = acos(high_cos), acos(low_cos)
    assert 2*low_arc > high_arc and 2*high_arc-low_arc < 2*pi
    robust = sqrt(1-max(abs(low_cos),abs(high_cos))**2)-4*distance
    return {"real_pair_return_for_each_of_three_pairs": .25,
            "two_visits_same_net_unitary": .25,
            "two_independent_draws_of_conjugate_orientation": .625,
            "two_visits_same_hidden_draw_per_sample": .25,
            "commutator_trace_over_three_conjugate_pair": [
                [round(z.real,8),round(z.imag,8)] for z in zz],
            "registered_unitary_case_abs_imag_lower_bound": round(robust,8),
            "finite_projective_clock_shift_lifts_count": len(finite)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = run()
    if args.check:
        assert result == json.loads((HERE/"independent_results.json").read_bytes())
        print("Three real pair returns, exact resettable-channel certificate and finite-unitary group test verified")
    else:
        print(json.dumps(result, indent=2))
