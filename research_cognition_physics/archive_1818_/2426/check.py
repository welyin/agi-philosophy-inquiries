"""Check full TT sums and sharp angular moment bounds on genuinely escaping packets."""
import argparse
from fractions import Fraction
import hashlib
import json
from math import cos, pi, sin, sqrt
from pathlib import Path

import numpy as np


def evaluate(direction, weight):
    n = np.array([0., 0., 1.])
    projection = np.eye(3)-np.outer(n, n)
    tt = np.zeros((3, 3))
    for ray, share in zip(direction, weight):
        projected = projection @ ray
        tt += share*(np.outer(projected, projected) -
                     projection*np.dot(projected, projected)/2)/(1-np.dot(ray, n))
    second = (direction.T * weight) @ direction
    assert np.allclose(np.linalg.norm(direction, axis=1), 1)
    assert np.allclose(direction.T @ weight, 0)
    assert np.allclose(second, np.eye(3)/3)
    assert np.isclose(sum(weight), 1)
    mu = direction[:, 2]
    phase = (direction[:, 0]+1j*direction[:, 1])**2/(1-mu**2)
    direct = np.sum(weight*(1+mu)*phase)
    assert abs(2*(tt[0, 0]+1j*tt[0, 1])-direct) < 2e-13
    return direct


def rotate(rays, angle):
    rotation = np.array([[cos(angle), -sin(angle), 0],
                         [sin(angle), cos(angle), 0], [0, 0, 1]])
    return rays @ rotation.T


def compute():
    folder = Path(__file__).parent
    config = json.loads((folder/"inputs.json").read_text(encoding="utf-8"))
    charges = json.loads((folder.parent/"2421"/"results.json").read_text(encoding="utf-8"))
    counts = charges["trained_and_direct_receipts"]
    both = counts["1"]["both_one"]
    total = charges["denominator_all_six"]
    assert counts["-1"]["both_one"] == 0
    triggered = Fraction(both, total)
    u = 1/sqrt(2)
    triad = np.array([[u, 0., u], [0., 1., 0.], [u, 0., -u]])
    a, b = sqrt(2/3), 1/sqrt(3)
    balanced = np.array([[a, 0, b], [-a, 0, b], [0, a, -b], [0, -a, -b]])
    families = [(np.vstack([triad,-triad]), Fraction(1,3)),
                (balanced, 1/sqrt(3))]
    checks = []
    for rays, radius in families:
        for phase in (0., .27, pi/2):
            plus = rotate(rays,phase)
            minus = rotate(rays,phase+pi/2)
            for fraction in (0., .17, .5, 1.):
                weights = np.r_[np.full(len(rays),fraction/len(rays)),
                                np.full(len(rays),(1-fraction)/len(rays))]
                measured = evaluate(np.vstack([plus,minus]), weights)
                target = float(radius)*(2*fraction-1)*np.exp(2j*phase)
                assert abs(measured-target) < 2e-13
                checks.append(abs(measured-target))
    weighted = triggered*config["emitted_energy_in_gap_units"]
    return {"round":2426, "qualified_events":both, "total":total, "paid_rate":str(triggered),
            "strain_units_per_gap": "2 G gap/(R c^4)",
            "per_true_event_radii": ["2/3", "2/sqrt(3)"],
            "all_start_radii": [str(weighted/3), str(weighted)+"/sqrt(3)"],
            "aperture_mixture_and_rotation_tests":len(checks),
            "tensor_identity_residual_rounded":round(max(checks),12)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("results.json")
    payload = (json.dumps(compute(),ensure_ascii=False,indent=2)+"\n").encode()
    if args.check or path.exists():
        assert path.read_bytes() == payload
    else:
        path.write_bytes(payload)
    print("2426 main",hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
