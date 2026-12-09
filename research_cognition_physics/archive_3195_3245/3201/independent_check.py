"""Spin-one conditional arrival channel, including a physical spin reference."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


def channels():
    raise_spin = np.sqrt(2) * np.diag(np.ones(2), 1)
    spin = [(raise_spin+raise_spin.T)/2, (raise_spin-raise_spin.T)/(2j),
            np.diag([1.,0.,-1.])]
    operators = [np.eye(3)/np.sqrt(3), *(s/np.sqrt(2) for s in spin)]
    for i in range(3):
        for j in range(i, 3):
            element = (spin[i]@spin[j]+spin[j]@spin[i])/2
            for basis in operators:
                element = element - np.vdot(basis,element)*basis
            norm = np.linalg.norm(element)
            if norm > 1e-9:
                operators.append(element/norm)
    assert len(operators) == 9
    kraus = [[np.eye(3)], [s/np.sqrt(2) for s in spin],
             [np.sqrt(3/5)*a for a in operators[4:]]]
    # Finite quadrature of the covariant coherent-direction measure and reprepare channel.
    x, wx = leggauss(8)
    classic = []
    for c, w in zip(x, wx):
        for angle in 2*np.pi*np.arange(12)/12:
            v = np.array([(1+c)/2, np.sqrt((1-c*c)/2)*np.exp(1j*angle),
                          (1-c)/2*np.exp(2j*angle)])
            classic.append(np.sqrt(3*w/24)*np.outer(v,v.conj()))
    return kraus, classic


def analyze(kraus):
    total = sum(k.conj().T@k for k in kraus)
    assert np.allclose(total,np.eye(3))
    rho = sum(np.outer(k[:,0],k[:,0].conj()) for k in kraus)
    probs = rho.diagonal().real
    m = probs[0] - probs[2]
    q = 1 - 3*probs[1]
    fe = sum(abs(np.trace(k)/3)**2 for k in kraus)
    assert np.isclose((1+3*m+5*q)/9, fe)
    return {"probabilities_plus_zero_minus":[round(float(x),8) for x in probs],
            "dipole":round(float(m),8),"quadrupole":round(float(q),8),
            "entanglement_fidelity":round(float(fe),8)}


def calculate():
    ranks, classic = channels()
    mixture = [np.sqrt(2/3)*k for k in ranks[0]]+[np.sqrt(1/3)*k for k in ranks[2]]
    return {"irreducible_rank_channels":[analyze(ks) for ks in ranks],
            "identity_rank2_mixture":analyze(mixture), "measure_reprepare":analyze(classic)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    actual = calculate()
    if args.check:
        assert actual == json.loads(Path(__file__).with_name("independent_results.json").read_bytes())
    else:
        print(json.dumps(actual,indent=2))
