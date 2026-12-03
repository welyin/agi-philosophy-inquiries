"""One clean three-rail bus, source Ramsey holdout and finite dirty-bus witnesses."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def seed_pair():
    sys.path.insert(0, str(HERE.parents[2] / "猜想/知行闭环的分化与物质生成猜想/闭环分化验证"))
    import quantum_recursive_ports as seed
    state, time = seed.tick(seed.seed(0, 0), 0, 7)
    bell = state[1, 0, 0, :2, :2, 0, 0, 0]
    y = np.array([[1, 1], [1j, -1j]]) / math.sqrt(2)
    bell = y.conj().T @ bell @ y
    assert time == 1
    np.testing.assert_allclose(bell, np.eye(2) / math.sqrt(2), atol=1e-12)
    return bell


def shift(d, power):
    return np.roll(np.eye(d, dtype=complex), power, axis=0)


def closed_comparator(u, v, theta):
    # Chronological A, B, local source contact, B, A.
    contact = np.diag([np.exp(-1j * theta), 1., 1.])
    return shift(3, -u) @ shift(3, v) @ contact @ shift(3, -v) @ shift(3, u)


def dirty_commutator(d, bits_u, bits_v, ell=1):
    x = shift(d, bits_u)
    z = np.diag(np.exp(2j * np.pi * ell * bits_v * np.arange(d) / d))
    return z @ x @ z.conj().T @ x.conj().T


def discrete_witness(d):
    """Check on every input bus including arbitrary purifying partners."""
    theta = 2 * np.pi / d
    gamma = theta / 3
    alpha = np.array([-2 * gamma, -gamma, 0.])
    beta = np.array([0., 2 * gamma, gamma])
    eye = np.eye(d)
    full, code = 0., 0.
    for u, v in itertools.product(range(3), repeat=2):
        unitary = eye.copy().astype(complex)
        for t in range(3):
            unitary = dirty_commutator(d, int(u == t), int(v == t)) @ unitary
        full = max(full, np.max(abs(unitary - np.exp(1j * theta * (u == v)) * eye)))
        local = np.exp(1j * (alpha[u] + beta[v]))
        logical = local * dirty_commutator(d, int(u == 0), int(v == 0))
        if (v - u) % 3 < 2:
            code = max(code, np.max(abs(logical - np.exp(1j * gamma * (u == v)) * eye)))
    assert max(full, code) < 1e-12
    return [d, round(theta, 10), round(gamma, 10)]


def code_recovery(theta, bell):
    """Keep an explicit old S and inaccessible old R; trace out the lost station."""
    logical_target = (np.diag([np.exp(-1j * theta), 1]) @ bell).reshape(-1)
    fidelity = []
    for lost in range(3):
        # Explicit decoding array: recovered S,R, syndrome, lost coordinate,
        # and the memory and label after the two uncomputations.
        state = np.zeros((2, 2, 3, 3, 3, 3), complex)
        survivors = [s for s in range(3) if s != lost]
        i, j = survivors
        for k, r, t in itertools.product(range(2), range(2), range(3)):
            labels = [(t + s * k) % 3 for s in range(3)]
            logical = ((labels[j] - labels[i]) * pow(j - i, -1, 3)) % 3
            synd = (labels[i] + (lost - i) * logical) % 3
            output_memory = closed_comparator(labels[0], labels[1], theta)[:, 0]
            state[k, r, synd, labels[lost], :, (logical-k) % 3] += (
                bell[k, r] * output_memory / math.sqrt(3)
            )
        matrix = state.reshape(4, -1)
        density = matrix @ matrix.conj().T
        fidelity.append(float(np.vdot(logical_target, density @ logical_target).real))
    np.testing.assert_allclose(fidelity, np.ones(3), atol=1e-12)
    return [round(f, 10) for f in fidelity]


def run(inp):
    theta = inp["source_exposure_rad"]
    bell = seed_pair()
    weight = np.array(inp["messenger_populations"])
    clean, dark = np.zeros((3, 3), complex), np.zeros((3, 3), complex)
    for u, v in itertools.product(range(3), repeat=2):
        residual = inp["stationary_additive_phase_A_rad"][u] + inp["stationary_additive_phase_B_rad"][v]
        unitary = closed_comparator(u, v, theta)
        np.testing.assert_allclose(unitary[:, 0],
            np.eye(3)[:, 0] * np.exp(-1j * theta * (u == v)), atol=1e-12)
        clean[u, v] = np.exp(1j * residual) * unitary[0, 0]
        dark[u, v] = np.exp(1j * residual) * closed_comparator(u, v, inp["source_off_rad"])[0, 0]
    def plaquette(m):
        return m[0, 0] * m[1, 2] / (m[0, 2] * m[1, 0])
    cross = plaquette(clean) / plaquette(dark)
    np.testing.assert_allclose(cross, np.exp(-1j * theta), atol=1e-12)
    gamma = sum(weight[m] * closed_comparator(0, 0, theta)[m, m]
                * closed_comparator(0, 1, theta)[m, m].conjugate() for m in range(3))
    analytic = weight[0] * np.exp(-1j * theta) + weight[1] * np.exp(1j * theta) + weight[2]
    np.testing.assert_allclose(gamma, analytic, atol=1e-12)
    incoming = np.diag(weight)
    for u, v in itertools.product(range(3), repeat=2):
        operation = closed_comparator(u, v, theta)
        np.testing.assert_allclose(operation @ incoming @ operation.conj().T, incoming, atol=1e-12)
    prepared = np.column_stack([shift(3, u)[:, 0] for u in range(3)])
    np.testing.assert_allclose(prepared.conj().T @ prepared, np.eye(3), atol=1e-12)
    dim = inp["clean_messenger_levels"]
    four_corner_floor = abs(1 - np.exp(1j * dim * theta)) / (4 * dim)
    six_site_floor = abs(1 - np.exp(3j * dim * theta)) / (6 * dim)
    # Compare a directly calibrated local two-rail Ramsey exposure to a four-pair phase loop.
    return {
        "round": 2477,
        "actual_archived_first_birth_probability": 1,
        "clean_full_table_eq_gaps_tested": 9,
        "clean_states_rank_after_A": int(np.linalg.matrix_rank(prepared)),
        "dirty_dim3_full_table_max_branch_operator_norm_error_lower_bound": round(four_corner_floor, 10),
        "dirty_dim3_code_six_sites_max_branch_operator_norm_error_lower_bound": round(six_site_floor, 10),
        "source_only_Ramsey_complex_visibility": [round(math.cos(theta), 10), round(-math.sin(theta), 10)],
        "source_on_off_cross_plaquette": [round(cross.real, 10), round(cross.imag, 10)],
        "coherence_after_return_of_mixed_messenger": [round(gamma.real, 10), round(gamma.imag, 10)],
        "mixed_bus_best_phase_corrected_Bell_fidelity": round((1 + abs(gamma)) / 2, 10),
        "uniform_bus_visibility_at_theta_2pi_over_3": round(abs((1+2*math.cos(2*math.pi/3))/3), 10),
        "clean_after_erasure_fidelity_by_station": code_recovery(theta, bell),
        "dirty_bus_dim_full_table_step_code_only_step": [discrete_witness(d) for d in inp["unknown_messenger_dimensions"]],
        "smallest_positive_code_only_angle_at_dim_3_rad": round(2*math.pi/9, 10),
        "dark_source_other_setting_added_controller_plaquette_rad_that_would_mimic_signal": round(-theta, 10),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    value = run(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    output = (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()
    path = HERE / "results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise SystemExit("Mismatch with the saved results")
    else:
        path.write_bytes(output)
    print(hashlib.sha256(output).hexdigest()[:12])
