"""Fixed-clamp spectra and independently imaged transport distances for the same two atoms."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def levels(a, force, curvature, probe_center, m, omega):
    # Diagonalize in the *unshifted* harmonic basis; obtain position directly from the vectors.
    n = 52
    position = np.diag(np.sqrt(np.arange(1, n)/(2*m*omega)), 1)
    position += position.T
    eye = np.eye(n)
    shifted = position - probe_center*eye
    base = np.diag(omega*(np.arange(n) + .5))
    matrix = base + .5*m*omega**2*(a*a*eye-2*a*position)
    matrix += .5*curvature*shifted @ shifted - force*position
    vals, vectors = np.linalg.eigh(matrix)
    return vals[:2], (vectors[:, 0] @ position @ vectors[:, 0])


def run():
    old = json.loads((HERE.parent/"2112/results.json").read_bytes())
    gap = old["two_prepaid_children_return_banks"]
    omega = old["half_packet_gap"]  # hbar=1
    m, d = 1, 2
    k = m*omega**2
    curvature, f, probe_center = k/4, 1/8, 1/2
    rows = []
    for stiffness, applied, center in ((0,0,0), (curvature,0,probe_center),
                                        (curvature,f,probe_center),(curvature,-f,probe_center),
                                        (curvature,f,probe_center+.5)):
        left, x_left = levels(0, applied, stiffness, center, m, omega)
        right, x_right = levels(d, applied, stiffness, center, m, omega)
        promote = left[1]-left[0]
        split = gap+right[0]-left[1]
        diff = k/(k+stiffness)*(.5*stiffness*(d*d-2*d*center)-applied*d)
        assert abs(promote-math.sqrt((k+stiffness)/m)) < 1e-10
        assert abs(promote+split-gap-diff) < 1e-10
        assert abs(x_right-x_left-d*k/(k+stiffness)) < 1e-10
        rows.append([round(float(v),9) for v in (stiffness,applied,center,promote,split,
                                                  promote+split,x_right-x_left)])
    odd_in_force = rows[3][5]-rows[2][5]
    from_images = 2*f*rows[2][6]
    assert abs(odd_in_force - from_images) < 1e-10
    assert abs((rows[4][5]-rows[2][5]) + curvature*.5*rows[2][6]) < 1e-10
    return {"units":"hbar=m=1, energies relative to round 2112",
            "columns":["curvature","force","probe_center","promotion","trigger_gap","sum","imaged_distance"],
            "trial_rows":rows,"force_reversal_difference":round(odd_in_force,9),
            "translated_curvature_center_difference":round(rows[4][5]-rows[2][5],9),
            "additional_support_shift_example_at_nonzero_curvature":round(.4*curvature,9)}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    dest=HERE/"independent_results.json"
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    if parser.parse_args().check:
        if dest.read_bytes()!=raw:
            raise ValueError("Trap spectra or imaged distances changed")
    else:
        dest.write_bytes(raw)
    print("2114 fixed-clamp force reversal",hashlib.sha256(raw).hexdigest()[:12])
