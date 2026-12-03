"""Reconstruct heat, retained public records, and a common-phase holdout on five qubits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def calculate():
    # F,A,B are degenerate ancestry/receipt bits; the last two bits have equal gaps.
    flip = np.array([[0., 1.], [1., 0.]])
    flag_observable = np.kron(np.kron(flip, flip), flip)
    parity_read = np.kron(flag_observable, np.eye(4))
    sector_one = np.diag([0, 1, 1, 0])
    applied = np.eye(32)
    swap = np.eye(4)[[0, 2, 1, 3]]
    for f in (3, 7):  # both physically delivered receipt bits authorize
        applied[4*f:4*f+4, 4*f:4*f+4] = swap
    h = np.diag(np.tile([0., 1., 1., 2.], 8))
    assert np.allclose(applied.T @ h @ applied, h)
    ancestry = np.zeros(8)
    ancestry[[0, 7]] = np.sqrt(.5)
    # Order 00,01,10,11. Both local occupation probabilities are thermal at positive T.
    diagonal = np.array([.41, .14, .44, .01])
    outputs = []
    for coherence in (0., .2, -.2):
        payload = np.diag(diagonal)
        payload[1, 2] = payload[2, 1] = coherence
        assert np.linalg.eigvalsh(payload).min() >= -1e-12
        point = np.kron(np.outer(ancestry, ancestry), payload)
        joint = applied @ point @ applied.T
        assert np.isclose(np.trace(joint), 1.)
        conditional = joint[-4:, -4:] * 2
        receiver_number = np.diag([0., 1., 0., 1.])
        net_energy = np.trace((conditional-payload)@receiver_number)
        assert np.isclose(net_energy, .30)
        parity = np.trace(joint@parity_read)
        sector_parity = np.trace(joint@np.kron(flag_observable, sector_one))/(diagonal[1]+diagonal[2])
        assert np.isclose(parity, diagonal[0]+diagonal[3]+2*coherence)
        assert np.isclose(sector_parity, 2*coherence/(diagonal[1]+diagonal[2]))
        # Trace out any copy: neither remaining party gets the full interference independently.
        tensor = joint.reshape([2]*10)
        for index in range(3):
            remaining = np.trace(tensor, axis1=index, axis2=index+5).reshape((16, 16))
            assert np.isclose(np.trace(remaining @ np.kron(np.kron(flip,flip),np.eye(4))), 0.)
        partial_transpose = payload.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
        minimum = np.linalg.eigvalsh(partial_transpose).min()
        assert (abs(parity-diagonal[0]-diagonal[3]) > 2*np.sqrt(diagonal[0]*diagonal[3])) == (minimum < 0)
        outputs.append({"coherence": coherence, "joint_three_flag_X_parity": round(float(parity),9),
                        "parity_conditioned_on_total_energy_one": round(float(sector_parity),9),
                        "minimum_PT_eigenvalue": round(float(minimum),9)})
    return {"energy_unit": "common carrier gap; controls degenerate during ideal gate",
            "preparation_populations_00_01_10_11": diagonal.tolist(),
            "authorized_probability": .5, "heat_sign_probabilities_given_authorized_plus_minus_zero": [.44,.14,.42],
            "mean_receiver_energy_gain_per_start": .15,
            "separable_allowed_parity_interval_given_populations": np.round(
                .42 + np.array([-1.,1.])*2*np.sqrt(.41*.01),9).tolist(),
            "phase_readouts": outputs}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    check = cli.parse_args().check
    raw = (json.dumps(calculate(), indent=2) + "\n").encode()
    path = HERE/"independent_results.json"
    if check or path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Five-register audit changed")
    else:
        with path.open("xb") as out:
            out.write(raw)
    print("2391 independent", hashlib.sha256(raw).hexdigest()[:12])
