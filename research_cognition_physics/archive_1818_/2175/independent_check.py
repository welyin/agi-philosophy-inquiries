"""Three mechanical probes reading the two thermal branches of one encoded parent."""
import argparse
import json
from math import exp, log, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def run():
    # Momentum is in units of the calibrated single-site impulse K. Set hbar=M=K=1.
    low = np.array([[1/sqrt(2), 1/sqrt(6)], [-1/sqrt(2), 1/sqrt(6)], [0, -2/sqrt(6)]])
    # Rows of the upper code label the one empty site, in the same order.
    high = (np.ones((3, 3)) - np.eye(3)) @ low
    assert np.allclose(high, -low)
    # A product of local conditional translations. Integrate the actual Choi
    # projection over the two measured relative-position wave functions.
    frame = np.array([[1,-1,0], [1,1,-2]], dtype=float) / np.array([[sqrt(2)], [sqrt(6)]])
    nodes, weights = np.polynomial.hermite.hermgauss(32)
    weights = weights / sqrt(np.pi)
    cases = []
    for width in (0.25, 1, 2):
        hits = np.zeros(2)
        for i, u in enumerate(nodes):
            for j, v in enumerate(nodes):
                x = sqrt(2) * width * (np.array([u,v]) @ frame)
                for branch, (basis, occ) in enumerate(((low,np.eye(3)), (high,1-np.eye(3)))):
                    kick = np.diag(np.exp(1j * (occ @ x)))
                    amplitude = np.trace(basis.T @ kick @ basis) / 2
                    hits[branch] += abs(amplitude)**2 * weights[i]*weights[j]
        expected = (1 + 2*exp(-width**2)) / 3
        assert np.allclose(hits, expected, atol=2e-12, rtol=0)
        cases.append(dict(K_sigma_over_hbar=width, Bell=round(expected,10),
                          heat_and_Bell=round(expected/4,10),
                          min_relative_kinetic_in_K2_over_M=round(1/(4*width**2),10)))
    # Independent COM calibration: all low configurations give total kick one,
    # all high give two. Their relative kick energy is identical.
    for r, occ in ((1,np.eye(3)), (2,1-np.eye(3))):
        assert np.all(occ.sum(axis=1) == r)
        assert np.allclose(np.sum((occ @ frame.T)**2,axis=1)/2, 1/3)
    return dict(assumptions="isotropic minimum-uncertainty relative Gaussians, zero initial momenta",
                cases=cases, total_kicks_low_high=[1,2],
                relative_kick_energy_in_K2_over_M=round(1/3,10),
                kinetic_cost_for_Bell_0p99_in_K2_over_M=round(1/(-4*log(1-.015)),10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = run()
    if args.check:
        assert data == json.loads((HERE/"independent_results.json").read_bytes())
        print("Independent local recoil, centre-of-mass and original partner checks verified")
    else:
        print(json.dumps(data, indent=2))
