"""Direct number-conserving two-beamsplitter check, keeping the original partner."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent


def single_beamsplitter(n, environment, kept, eta):
    lost = n + environment - kept
    if lost < 0:
        return 0.0
    t, r = math.sqrt(eta), math.sqrt(1 - eta)
    value = 0.0
    for j in range(max(0, kept - environment), min(kept, n) + 1):
        k = kept - j
        value += (math.comb(n, j) * math.comb(environment, k)
                  * t**(j + environment - k) * r**(n - j) * (-r)**k)
    return value * math.sqrt(math.factorial(kept) * math.factorial(lost)
                             / (math.factorial(n) * math.factorial(environment)))


def two_photon_output(gamma, z, cutoff=11):
    state = np.zeros((6, 6))
    for ep in range(cutoff + 1):
        for em in range(cutoff + 1):
            paths = {}
            for old in range(2):
                n_plus, n_minus = 1 - old, old
                for j in range(3):
                    out_p, out_m = 2 - j, j
                    left = (n_plus + ep - out_p, n_minus + em - out_m)
                    if min(left) < 0:
                        continue
                    amplitude = (single_beamsplitter(n_plus, ep, out_p, 1 - gamma)
                                 * single_beamsplitter(n_minus, em, out_m, 1 - gamma))
                    paths.setdefault(left, np.zeros(6))[3 * old + j] += amplitude / math.sqrt(2)
            for v in paths.values():
                state += (1 - z)**2 * z**(ep + em) * np.outer(v, v)
    return state


def dephase_pair(density, visibility):
    # A static U(1) phase on the minus mode is 0 or pi according to a private bit.
    parity = np.tile(np.array([1, -1, 1]), 2)
    return ((1 + visibility) * density
            + (1 - visibility) * density * np.outer(parity, parity)) / 2


def negativity(density, remote_dim):
    pt = density.reshape(2, remote_dim, 2, remote_dim).transpose(2, 1, 0, 3)
    eigenvalues = np.linalg.eigvalsh(pt.reshape(2 * remote_dim, -1))
    return -float(np.minimum(eigenvalues, 0).sum())


def one_survivor(density):
    split = np.zeros((4, 3))
    split[0, 0] = split[3, 2] = 1
    split[1:3, 1] = 1 / math.sqrt(2)
    embed = np.kron(np.eye(2), split)
    combined = (embed @ density @ embed.T).reshape(2, 2, 2, 2, 2, 2)
    return np.trace(combined, axis1=2, axis2=5).reshape(4, 4)


def rounded(value):
    return float(f"{value:.11g}")


def evaluate(gamma):
    w = 0.45
    z = math.exp(-4 * math.pi * w)
    n = z / (1 - z)
    eta = 1 - gamma
    g, d = 1 + gamma * n, gamma * n
    a = eta / g
    t = a / (a + (1 - a) * d)
    raw = two_photon_output(gamma, z)
    q = np.trace(raw)
    assert math.isclose(q, 3 * d * (a + (1 - a) * d) / g**4, rel_tol=2e-12)
    bell = np.array([1, 0, 0, 1]) / math.sqrt(2)
    v = 1 / 8
    measured = dephase_pair(raw / q, v)
    reduced = one_survivor(measured)
    total_neg = negativity(measured, 3)
    one_fid = bell @ reduced @ bell
    assert math.isclose(total_neg, max(t * (1 + math.sqrt(1 + 8 * v**2)) - 2, 0) / 6,
                        abs_tol=1e-12)
    assert math.isclose(one_fid, (1 + (2 * t / 3) * (1 + 2 * v)) / 4, abs_tol=1e-12)
    assert negativity(reduced, 2) < 1e-13
    assert negativity(dephase_pair(raw / q, 0), 3) < 1e-13
    assert np.allclose(np.diag(dephase_pair(raw / q, 0)), np.diag(measured))
    aa, bb, cc = measured[1, 1], measured[3, 3], abs(measured[0, 4])
    # (c-e)^2 > (a+e)(b+e) for independent additive box errors.
    error_budget = (cc**2 - aa * bb) / (2 * cc + aa + bb)
    xi = 0.2
    source = 2 * xi * (1 - xi)**2
    return {
        "gamma": rounded(gamma), "two_photons_given_one": rounded(q), "conditional_clone_weight": rounded(t),
        "one_output_Bell_after_phase": rounded(one_fid),
        "joint_two_boson_negativity_after_phase": rounded(total_neg),
        "witness_diagonals_and_real_coherence": list(map(rounded, [aa, bb, cc])),
        "conditional_density_entry_strict_error_ceiling": rounded(error_budget),
        "both_occupancy_flags_and_two_separate_outputs_all_preparations": rounded(source * q / 2),
        "discarded_environment_weight_upper": rounded(2 * z**12),
    }


def calculate():
    return {"frequency_r_h": 0.45, "phase_visibility": "1/8",
            "round_radial_absorption_prediction": evaluate(0.080665095),
            "calibrated_absorption_settings": [evaluate(gamma) for gamma in [0.1, 0.5, 0.8]]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = json.dumps(calculate(), ensure_ascii=False, indent=2) + "\n"
    output = HERE / "independent_results.json"
    if args.check:
        assert output.read_text(encoding="utf-8") == payload
    else:
        output.write_text(payload, encoding="utf-8")
    print("2583 independent OK", hashlib.sha256(payload.encode()).hexdigest()[:12])
