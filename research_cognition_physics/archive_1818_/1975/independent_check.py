"""R1975 independent. Only basis-independent projectors or explicit rotations are used."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])
Y = np.array([[0., -1j], [1j, 0.]])


def outer(v):
    return np.outer(v, v.conjugate())


def trace_distance(a, b):
    return float(np.sum(np.abs(np.linalg.eigvalsh(a - b))) / 2)


def twist(rho, parity):
    return (rho + parity @ rho @ parity.conj().T) / 2


def optical_packing():
    # Symmetric first-quantized two-particle amplitude; arbitrary normalized c.
    phase = 0.61
    kernel = np.diag([1, np.exp(1j*phase), 0]) / math.sqrt(2)
    max_singular = np.linalg.svd(kernel, compute_uv=False)[0]
    assert np.allclose(np.linalg.svd(kernel, compute_uv=False), [2**-0.5, 2**-0.5, 0])
    for theta in (0, 0.2, 0.8, math.pi/2):
        for psi in (-1.7, 0, 0.31, 2.7):
            mode = np.array([math.cos(theta), np.exp(1j*psi)*math.sin(theta), 0])
            amplitude = mode.conj() @ kernel @ mode.conj()
            assert abs(amplitude) <= max_singular + 1e-14
    # Row of a physical frequency-doubling interaction for the TWO same-site modes.
    noonday = np.array([1, np.exp(1j*phase)]) / math.sqrt(2)
    two_arm_row = np.array([1, np.exp(-1j*phase)])
    dark = np.array([1, -np.exp(1j*phase)]) / math.sqrt(2)
    assert abs(two_arm_row @ dark) < 1e-14
    return {"max_passive_two_low_in_one_mode": float(max_singular**2),
            "balanced_two_quadratic_vertices_in_units_of_one_arm_Fock_matrix_element":
                float(abs(two_arm_row @ noonday))}


def reference_read():
    xp = np.array([1, 1]) / math.sqrt(2)
    xm = np.array([1, -1]) / math.sqrt(2)
    r = np.sqrt([0.9, 0.1])
    flip = np.kron(Z, X)
    dist = trace_distance(twist(np.kron(outer(xp), outer(r)), flip),
                          twist(np.kron(outer(xm), outer(r)), flip))
    assert abs(dist - trace_distance(outer(r), X @ outer(r) @ X)) < 1e-14
    assert abs(dist - .8) < 1e-14
    return {"unnamed_pure_domain_orbit_overlap": float(abs(r @ X @ r)),
            "optimal_single_sign_success_without_return_requirement": (1 + dist)/2}


def paired_meter():
    # Tensor order (orientation, first packet, second packet); all views of the
    # orientation, including any purifying partner, are tested by operator equality.
    def rotation(r, angle):
        return math.cos(angle)*I - 1j*r*math.sin(angle)*Y

    def readout_effect(angles, parity):
        count_projector = (np.eye(4) + parity*np.kron(Z, Z)) / 2
        total = np.zeros((8, 8), dtype=complex)
        for index, r in enumerate((1, -1)):
            joint = np.kron(rotation(r, angles[0]), rotation(r, angles[1]))
            block = joint.conj().T @ count_projector @ joint
            total[index*4:index*4+4, index*4:index*4+4] = block
        return total

    for parity in (-1, 1):
        observed = readout_effect((math.pi/4, math.pi/4), parity)
        target = np.kron(I, (np.eye(4) + parity*np.kron(X, X))/2)
        assert np.max(abs(observed - target)) < 1e-14
    errors = [.03, .04]
    angles = [math.pi/4 + d for d in errors]
    xp = np.array([1, 1])/math.sqrt(2)
    r = np.array([1, 1])/math.sqrt(2)
    initial = np.kron(r, np.kron(xp, xp))
    correct = float(np.vdot(initial, readout_effect(angles, 1) @ initial).real)
    guarantee = (1 + math.prod(math.cos(2*d) for d in errors))/2
    assert abs(correct - guarantee) < 1e-14
    bell_min = 1.0
    for sign in (1, -1):
        packet = np.array([0, 1, sign, 0])/math.sqrt(2)
        initial_bell = np.kron(r, packet)
        for sense in (-1, 1):
            actual_angles = (math.pi/4 + errors[0], math.pi/4 + sense*errors[1])
            prob = np.vdot(initial_bell, readout_effect(actual_angles, sign) @ initial_bell)
            bell_min = min(bell_min, float(prob.real))
    assert abs(bell_min - math.cos(sum(errors))**2) < 1e-14
    return {"known_same_signs_min_correct_given_two_angle_error_caps": guarantee,
            "HL_LH_phase_holdout_min_correct_given_two_angle_error_caps": bell_min,
            "individual_pulse_angle_caps_rad": errors,
            "joint_coherent_roundtrip_half_diamond_upper_bound":
                min(1.0, sum(4*math.sin(d/2) for d in errors)),
            "leaked_separate_counts_domain_Bell_fidelity": .5,
            "fresh_independent_unbiased_domain_product_correct": .5}


def single_click():
    # Binary effect positivity, not an identification of different optical systems.
    eta = 1.56e-8
    p_hi = 1-eta
    bound = 2*math.sqrt(eta*p_hi)
    effect = np.array([[eta, bound/2], [bound/2, p_hi]])
    assert np.allclose(np.linalg.eigvalsh(effect), [0, 1])
    return {"illustrative_two_photon_port_probability": eta,
            "optimized_unconditional_single_click_probability_difference": bound,
            "balanced_unit_visibility_mean_click_probability": eta,
            "balanced_peak_to_trough": 2*eta,
            "Guerreiro_2014_observation_hours": 260,
            "observed_signal_bin_and_mean_background_counts": [80, 35]}


def freeze(obj):
    if isinstance(obj, dict):
        return {k: freeze(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [freeze(x) for x in obj]
    return round(float(obj), 13) if isinstance(obj, (float, np.floating)) else obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--write", action="store_true")
    args = parser.parse_args()
    computed = freeze({"packing": optical_packing(), "one": reference_read(),
                       "two": paired_meter(), "optical_port": single_click()})
    payload = json.dumps(computed, indent=2, ensure_ascii=False) + "\n"
    target = HERE / "independent_results.json"
    if args.write:
        target.write_text(payload, encoding="utf-8")
    elif json.loads(target.read_text(encoding="utf-8")) != computed:
        raise SystemExit("1975 independent result mismatch")
    print("1975 independent", hashlib.sha256(payload.encode()).hexdigest()[:12])
