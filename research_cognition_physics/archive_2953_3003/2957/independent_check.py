"""Five-state symmetric contact and independent certification of a terminal spin."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def symmetric_contact(source, duration):
    # Counts of labels (g1, g2, dock) for two symmetrically prepared tagged cargos.
    states = [(2, 0, 0), (1, 1, 0), (0, 2, 0), (1, 0, 1), (0, 1, 1)]
    base = np.array(source["photon_occupancies_at_excited"], float)
    legs = np.array(source["leg_half_gaps"]) / np.sqrt(base + 1)
    q = 2 * math.pi * source["mode"] / source["length"]
    p0 = 2 * math.pi * source["support_momentum_index"] / source["length"]
    mat = np.zeros((5, 5))
    for i, state in enumerate(states):
        n0, n1, parked = state
        nphot = base + [n0, n1]
        recoil = p0 - q * (nphot[0] - nphot[1])
        mat[i, i] = (recoil**2 / (2 * source["support_mass"])
                     + n1 * source["initial_g2_energy"] + parked * source["excitation_detuning"])
        if parked:
            continue
        for leg in (0, 1):
            if not state[leg]:
                continue
            end = list(state)
            end[leg] -= 1
            end[2] += 1
            j = states.index(tuple(end))
            mat[j, i] = mat[i, j] = legs[leg] * math.sqrt(state[leg] * nphot[leg])
    mat -= np.eye(5) * mat[0, 0]
    # Global row bound includes antisymmetric tagged states; each real configuration
    # has at most four single-leg neighbours and the same diagonal count energies.
    full_bound = max(abs(np.diag(mat))) + 4 * max(legs * np.sqrt(base + 2))
    step = -1j * duration * mat / 16
    gate = np.eye(5, dtype=complex)
    term = gate.copy()
    for degree in range(1, 25):
        term = term @ step / degree
        gate += term
    out = np.linalg.matrix_power(gate, 16)[:, 0]
    assert abs(np.vdot(out, out) - 1) < 1e-12
    return float(abs(out[0])**2), float(full_bound)


def check_channel(p):
    phi = np.array([1.0, 0.0, 0.0, 1.0]) / math.sqrt(2)
    bell = np.outer(phi, phi)
    erasure = math.sqrt(1 - p)
    ops = [np.vstack((math.sqrt(p) * np.eye(2), np.zeros((1, 2))))]
    for j in range(2):
        loss = np.zeros((3, 2))
        loss[2, j] = erasure
        ops.append(loss)
    result = np.zeros((6, 6))
    for k in ops:
        big = np.kron(np.eye(2), k)
        result += big @ bell @ big.T
    neg = -min(np.linalg.eigvalsh(result.reshape(2, 3, 2, 3).transpose(2, 1, 0, 3).reshape(6, 6)))
    projector = np.diag([1., 1., 0., 1., 1., 0.])
    target = np.array([1., 0., 0., 0., 1., 0.]) / math.sqrt(2)
    witness = np.outer(target, target) - projector / 2
    value = np.trace(witness @ result)
    dephased = np.trace(witness @ np.diag(np.diag(result)))
    assert abs(value - p / 2) < 1e-14 and abs(neg - p / 2) < 1e-14 and abs(dephased) < 1e-14
    return float(neg), float(value)


def compute():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    optical = json.loads((HERE / cfg["source_calibration"]).read_bytes())
    geometry = json.loads((HERE.parent / "../archive_2915_2952/2952" / "inputs.json").read_bytes())
    reach, norm_bound = symmetric_contact(optical, cfg["local_optical_time_after_first_layer"])
    J = 0.1 * math.exp(-2 * (math.sqrt(math.cosh(2 * geometry["s"])) - 1))
    full = math.pi * cfg["angle_over_pi"]
    weak = math.pi * cfg["weak_angle_over_pi"]
    beta_h, beta_c = cfg["preparation_betas"]
    gap = cfg["label_gap"]
    hot, cold = [1 / (1 + math.exp(b * gap)) for b in (beta_h, beta_c)]
    result = {"symmetric_contact_return": reach, "full_contact_norm_bound": norm_bound}
    for d, altered in [(d, False) for d in cfg["lengths"]] + [(cfg["angle_holdout"]["length"], True)]:
        angles = [full] * d
        if altered:
            angles[cfg["angle_holdout"]["layer"] - 1] = weak
        arrival = reach * math.prod(math.sin(a)**2 for a in angles)
        neg, witness = check_channel(arrival)
        duration = d * (full / J + cfg["guard_time_between_stages"]) + cfg["local_optical_time_after_first_layer"]
        dt = cfg["clock_start_or_stop_uncertainty"]
        implementation = (d * (cfg["independent_bond_angle_error"] + 2 * J * dt)
                          + 2 * norm_bound * dt
                          + cfg["independent_contact_norm_error"] * cfg["local_optical_time_after_first_layer"]
                          + duration * cfg["whole_sector_closed_edge_and_control_error_rate"])
        frac = math.sqrt(math.log(2 * 4 / cfg["joint_failure"]) / (2 * cfg["shots_per_configuration"]))
        # Additional relative-axis/clock certification is for the new Pauli readout.
        witness_hw = implementation + 1.5 * (cfg["source_and_number_event_bias"] + frac) + 0.001
        positive = arrival * hot * (1 - cold)
        negative = arrival * cold * (1 - hot)
        assert math.isclose(positive / negative, math.exp((beta_c - beta_h) * gap))
        assert witness > 2 * witness_hw
        result[str(d) + ("_weak" if altered else "")] = {
            "arrival": arrival, "bell_witness_unconditional": witness,
            "bell_partial_transpose_negativity": neg,
            "witness_halfwidth_including_extra_axis_calibration": witness_hw,
            "smallest_covered_observed_center": witness - witness_hw,
            "lower_limit_after_center_and_report_each_use_a_halfwidth": witness - 2 * witness_hw,
            "ideal_iid_unassisted_qubits_per_use": max(0., 2 * arrival - 1),
            "ideal_iid_two_way_assisted_qubits_per_use": arrival,
            "terminal_positive_negative_unit_energy_event_and_ratio": [positive, negative, positive / negative],
        }
    return result


def close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[key], b[key]) for key in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flag = parser.add_mutually_exclusive_group(required=True)
    flag.add_argument("--write", action="store_true")
    flag.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = HERE / "independent_results.json"
    res = compute()
    if args.write:
        out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    else:
        assert close(res, json.loads(out.read_bytes()))
        print("2957 independent symmetric contact, terminal witness, erasure capacity and signed heat verified")

