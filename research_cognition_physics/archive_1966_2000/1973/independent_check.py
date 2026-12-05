"""Static forces, absolute soft yields and one selected reciprocal vector mode."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def calculate():
    tree = runpy.run_path(str(HERE.parent / "../archive_1893_1929/1916" / "check.py"))["tree"]
    for sign in (1, -1):
        spectators, pairs = tree(sign)
        assert spectators == [sign, -sign] and pairs == [(-sign, sign), (sign, -sign)]

    # Charges are in units absorbing 4*pi. Each row is a species, not a sign branch.
    charges = np.array([[0.6, 0.8, 0.0], [0.8, -0.3, 0.4]])
    selected_mode = np.array([1., 0., 0.])
    static = charges @ charges.T
    visible = charges @ selected_mode
    residual = static - np.outer(visible, visible)
    np.testing.assert_allclose(residual, [[.64, -.24], [-.24, .25]], atol=1e-14)
    assert abs(np.linalg.det(residual) - .1024) < 1e-14

    # Re-express both forces and emitted amplitudes in the same non-canonical fields.
    frame = np.array([[1., 0.2, 0.], [0., 1.3, -0.4], [.1, 0., .8]])
    kinetic = frame.T @ frame
    currents = charges @ frame
    receiver_field = np.linalg.solve(frame, selected_mode)
    np.testing.assert_allclose(currents @ np.linalg.solve(kinetic, currents.T), static)
    np.testing.assert_allclose(currents @ receiver_field, visible)
    assert abs(receiver_field @ kinetic @ receiver_field - 1) < 1e-14

    # A receiver made solely of the same minimally coupled charged descendants
    # selects their own normalized vector; a passive extra orthogonal field is invisible.
    born_receiver = charges[0] / np.linalg.norm(charges[0])
    assert np.isclose((charges[0] @ born_receiver)**2, static[0, 0])
    one_species_currents = np.outer([1., -1., 1., -1.], charges[0])
    assert np.linalg.matrix_rank(one_species_currents) == 1

    width = np.sqrt(residual[0, 0] * residual[1, 1])
    force_bounds = visible.prod() + np.array([-width, width])
    for sign, endpoint in zip((-1, 1), force_bounds):
        other = np.array([visible[1], sign * np.sqrt(residual[1, 1]), 0.])
        assert np.isclose(other @ other, static[1, 1])
        assert np.isclose(charges[0] @ other, endpoint)

    # Match external kinematics so the transverse amplitudes in the held-out
    # band are proportional to (2,-1), including the sign/phase of both sources.
    weights = np.array([2., -1.])
    direct = weights @ charges
    assert np.isclose(direct @ direct, weights @ static @ weights)
    assert np.isclose((direct @ selected_mode)**2, (weights @ visible)**2)
    missing = np.linalg.norm(direct - (direct @ selected_mode)*selected_mode)**2
    assert np.isclose(missing, weights @ residual @ weights)

    # Simultaneous interval inputs; x,y are signed amplitudes established relative
    # to a common source. Diagonal static errors are bounds on the normalized force.
    x0, x1, y0, y1 = .595, .605, .795, .805
    h11_min = .99 - x1**2
    h22_min = .88 - y1**2
    h12_min, h12_max = .23 - x1*y1, .25 - x0*y0
    det_min = h11_min*h22_min - max(abs(h12_min), abs(h12_max))**2
    assert det_min > .07
    return {
        "illustrative_static_entries_CC_CD_DD": [1., .24, .89],
        "selected_signed_amplitudes": list(visible),
        "allowed_mixed_force_without_mixed_read": list(force_bounds),
        "residual_gram_determinant": float(np.linalg.det(residual)),
        "minimum_unseen_directions_for_example": int(np.linalg.matrix_rank(residual)),
        "conservative_determinant_lower_bound_with_errors": det_min,
        "mixed_source_normalized_inclusive_selected_unseen": [
            direct @ direct, (direct @ selected_mode)**2, missing],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    stable = {k: [round(float(x), 10) for x in v] if isinstance(v, list)
              else round(v, 10) for k, v in result.items()}
    wire = (json.dumps(stable, indent=2) + "\n").encode()
    path = HERE / "independent_results.json"
    if args.check:
        if json.loads(path.read_bytes()) != stable:
            raise ValueError("1973 independent readout changed")
    else:
        path.write_bytes(wire)
    print("1973 independent", hashlib.sha256(wire).hexdigest()[:12])
