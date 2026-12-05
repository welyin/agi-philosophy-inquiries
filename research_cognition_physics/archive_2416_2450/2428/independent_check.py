"""Sequential relative angles from the original three angular-momentum sectors."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def arm(a, b):
    result = np.zeros(16)
    result[4*a + b] = 1
    return result


def local_conversion(flag):
    result = np.zeros((16, 3))
    for sector in range(3):
        for anc in range(2):
            amplitude = 1 / math.sqrt(2)
            if sector == 1:
                local = 1 + anc
                amplitude /= math.sqrt(2)
            elif anc == flag:
                local = 0 if sector == 0 else 3
            else:
                continue
            result[:, sector] += amplitude * arm(local, local)
    return result


def run():
    middle = (arm(1, 1) + arm(2, 2)) / math.sqrt(2)
    target = np.column_stack([arm(0, 0), middle, arm(3, 3)])
    assert np.allclose(target.T @ target, np.eye(3))
    for flag in (0, 1):
        assert np.allclose(local_conversion(flag), target/math.sqrt(2))
    no_ent = [np.column_stack([arm(0, 0), arm(i, i), arm(3, 3)]) for i in (1, 2)]
    source = np.array([0.5, -1 / math.sqrt(2), 0.5])
    ideal = target @ source
    attained = sum(abs(np.dot(ideal, op @ source)) ** 2 for op in no_ent) / 2
    assert abs(attained - (3 + 2*math.sqrt(2))/8) < 1e-14
    for p in np.linspace(0, 1, 101):
        psi = np.array([math.sqrt(1-p), math.sqrt(p), 0])
        pure = target @ psi
        real = sum(np.outer(op @ psi, op @ psi) for op in no_ent) / 2
        distance = sum(abs(np.linalg.eigvalsh(np.outer(pure, pure) - real))) / 2
        formula = p/4 + math.sqrt(p*p/4 + 4*(1-1/math.sqrt(2))**2 * p*(1-p))/2
        assert abs(distance - formula) < 2e-14 and distance < 0.50000000001
    # A momentum-preserving local order comparison tests the middle sector.
    x = np.array([[0., 1.], [1., 0.]])
    z = np.diag([1., -1.])
    witness = np.kron(x,x) + np.kron(z,z)
    bell = np.array([1., 0., 0., 1.]) / math.sqrt(2)
    assert abs(bell @ witness @ bell - 2) < 1e-14
    # Direct two-angle integration of the four emitted order amplitudes.
    phi = 2 * math.pi * np.arange(48)/48
    e1 = np.exp(2j*phi[:, None])
    e2 = np.exp(2j*phi[None, :])
    amp = (1 - e1)*(1 - e2)/2
    prob = abs(amp)**2
    C1, C2 = 1 - np.cos(phi[:, None])**2/3, 1 - np.cos(phi[None, :])**2/3
    assert abs(prob.mean() - 1) < 1e-14
    assert abs(np.mean(prob * C1 * C2) - float(Fraction(11,12)**2)) < 1e-13
    return {
        "scope": "two paid emissions; fixed returned local total charge; no exchange between the separated sites",
        "local_twice_emitted_total_m": [-1,0,1],
        "weights_both_input_and_product_target": ["1/4", "1/2", "1/4"],
        "ideal_C_per_delivery": "11/12", "ideal_joint_C1C2": "121/144",
        "max_deterministic_overlap_with_product_target_without_shared_neutral_entanglement":
            round(attained, 12),
        "best_half_diamond_distance_without_neutral_entanglement": "1/2",
        "central_order_X_X_plus_Z_Z": {"separable_ceiling": 1, "ideal": 2, "central_probability": "1/2"},
        "one_prepaid_neutral_Bell": {"public_flag_probabilities": ["1/2", "1/2"],
                                      "full_input_map": "both branches V/sqrt(2)"},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    filename = Path(__file__).with_name("independent_results.json")
    data = (json.dumps(run(), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if args.check:
        if filename.read_bytes() != data:
            raise SystemExit("2428 independent results differ")
    else:
        with filename.open("xb") as f:
            f.write(data)
    print("2428 independent", hashlib.sha256(data).hexdigest()[:12])
