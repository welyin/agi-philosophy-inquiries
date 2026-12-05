"""Ramsey comparison and partner recovery on the actual spent 1985 thermal pair."""
import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0.,1.],[1.,0.]])
MIX = (I - 1j * X) / math.sqrt(2)


def calculate():
    old = runpy.run_path(str(HERE.parent / "1985/independent_check.py"))
    gap = json.loads((HERE.parent / "1985/independent_results.json").read_bytes())["gap_Estar"]
    geom = json.loads((HERE.parent / "../archive_1855_1892/1865/results.json").read_bytes())["static"]
    proper_ratio = geom["K"]
    g = gap / 2
    h0 = g * (np.kron(X, I) - np.kron(I, np.diag([1.,-1.])))
    v = 2 * g / math.sqrt(3) * np.kron(np.diag([1.,-1.]), X)
    u = old["exp_h"](h0 + v, math.pi * math.sqrt(3) / (4 * g))
    start = np.kron(I / 2, np.diag([.75,.25]))
    evolved = u @ start @ u.conj().T
    s, b, _ = old["contact"](g, math.pi/2, 1)
    np.testing.assert_allclose(evolved, np.kron(s, b), atol=1e-12)
    xplus, xminus = (np.array([1,v]) / math.sqrt(2) for v in (1,-1))
    arms = np.column_stack([np.kron(xminus, I[:,1]), np.kron(xplus, I[:,0])])
    block = arms.conj().T @ evolved @ arms
    ready = float(np.trace(block).real)
    np.testing.assert_allclose(block, np.diag([3/8, 1/8]), atol=1e-12)
    clock = MIX @ (block / ready) @ MIX.conj().T
    equal_temperature = np.kron(.75*np.outer(xminus,xminus) + .25*np.outer(xplus,xplus),
                                 np.diag([.75,.25]))
    null = arms.conj().T @ equal_temperature @ arms
    np.testing.assert_allclose(null / np.trace(null), I/2, atol=1e-12)

    # One excitation in four genuinely supported rails: ordered by neutral
    # label i and arm j. Decode back to the two factors only after reunion.
    bell = np.array([1,0,0,1]) / math.sqrt(2)
    input_with_partner = np.outer(bell, bell)
    def run(angles):
        phases = np.diag([np.exp(-1j * angle * arm)
                          for partner in range(2) for angle in angles for arm in (0,1)])
        state = phases @ np.kron(input_with_partner, clock) @ phases.conj().T
        undo_mixer = np.kron(np.eye(4), MIX.conj().T)
        recovered = undo_mixer @ state @ undo_mixer.conj().T
        data_and_partner = recovered.reshape(4,2,4,2).trace(axis1=1, axis2=3)
        arm = recovered.reshape(4,2,4,2).trace(axis1=0, axis2=2)
        return data_and_partner, float(arm[0,0].real)

    held = []
    for phi in (0, math.pi/2, math.pi):
        out, arm0 = run([phi, phi])
        np.testing.assert_allclose(out, input_with_partner, atol=1e-12)
        assert abs(arm0 - (.5+.25*math.cos(phi))) < 1e-12
        held.append(arm0 * ready)
    drift = math.pi / 3
    out, witness = run([math.pi/2 - drift/2, math.pi/2 + drift/2])
    coherence = 2 * out[0,3]
    eta = (1+np.exp(1j*drift))/2
    np.testing.assert_allclose(coherence, eta, atol=1e-12)
    assert abs(witness-.5) < 1e-12
    numbers = {
        "true_one_excitation_ready_probability": ready,
        "both_Gibbs_reference_ready_probability": float(np.trace(null).real),
        "quarter_fringe_inner_clock_hbar_over_Estar": math.pi/(2*gap*(proper_ratio-1)),
        "all_ready_B_high_joint_at_0_quarter_half": held,
        "split_labels_common_quadrature_read_when_mismatch_pi_over_three": witness,
        "optimal_data_only_half_diamond_when_mismatch_pi_over_three": (1-abs(eta))/2,
        "Bell_partner_return_without_phase_repair": float(np.trace(out@input_with_partner).real),
    }
    return {key: ([round(x,10) for x in value] if isinstance(value,list) else round(value,10))
            for key,value in numbers.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    checking = p.parse_args().check
    data = (json.dumps(calculate(), indent=2) + "\n").encode()
    path = HERE / "independent_results.json"
    if checking:
        if path.read_bytes() != data:
            raise ValueError("thermal clock and stored data changed")
    else:
        path.write_bytes(data)
    print("1991 independent", hashlib.sha256(data).hexdigest()[:12])
