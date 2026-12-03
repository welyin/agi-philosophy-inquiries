"""Finite-momentum helicity witness for the locally conserved two-body conversion."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


def check():
    masses = [2, 3, 5]
    p = 1.5
    energies = [math.hypot(p, mass) for mass in masses[:2]]
    v = p / energies[0]
    bank_gap = sum(energies) - masses[2]
    assert bank_gap > 0 and abs(masses[2]+bank_gap-sum(energies)) < 1e-12
    colour_swap = np.eye(9).reshape(3, 3, 3, 3).transpose(1, 0, 2, 3).reshape(9, 9)
    # A colour-unknown first matter and a calibrated, uncorrelated second one.
    P = (np.eye(9) - colour_swap) / 2
    assert np.allclose(np.trace(P.reshape(3, 3, 3, 3), axis1=1, axis2=3)/3, np.eye(3)/3)
    singlet = np.array([0, 1, -1, 0])/math.sqrt(2)
    zero, one = np.eye(2)
    rates = {}
    for coupling in [0, 1, -1]:
        filt = np.diag(np.sqrt(1 - coupling*v*np.array([1, -1])))
        analyser = np.kron(filt, np.eye(2)) @ singlet
        assert np.isclose(analyser @ analyser, 1)
        # Exact resonant Hamiltonian on spin input and one output+bank mode.
        H = np.zeros((5, 5))
        H[4, :4] = H[:4, 4] = analyser
        eig, frame = np.linalg.eigh(H)
        transfer = (frame*np.exp(-1j*math.pi*eig/2)) @ frame.T
        assert np.allclose(transfer.conj().T @ transfer, np.eye(5))
        row = []
        for ha, hb in itertools.product([1, -1], repeat=2):
            state = np.kron(zero if ha == 1 else one, one if hb == 1 else zero)
            observed = abs(transfer[4, :4] @ state)**2 / 3
            predicted = (1 + ha*hb)*(1-coupling*v*ha)/12
            assert abs(observed - predicted) < 1e-13
            row.append(round(observed, 10))
        assert np.isclose(sum(row)/4, 1/12)
        rates[str(coupling)] = row
    # Invariant under proper simultaneous spatial rotations: explicitly check one oblique axis.
    rot = np.array([[1, -1], [1, 1]])/math.sqrt(2)
    filt_z = np.diag(np.sqrt([1-v, 1+v]))
    assert np.allclose(np.kron(rot, rot) @ np.kron(filt_z, np.eye(2)) @ singlet,
                       np.kron(rot @ filt_z @ rot.T, np.eye(2)) @ singlet)
    return {"momentum": p, "incoming_speed_a": v, "compensated_energy_quantum": round(bank_gap, 10),
            "helicities_in_order": ["++","+-","-+","--"], "rates_by_lambda": rates,
            "unpolarised_all_models": round(1/12, 10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = check()
    output = json.dumps(result, indent=2) + "\n"
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert json.loads(target.read_text(encoding="utf8")) == result
    else:
        target.write_text(output, encoding="utf8")
    print("1927 independent", hashlib.sha256(output.encode()).hexdigest()[:12])
