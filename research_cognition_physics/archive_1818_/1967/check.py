"""Recalculate two-address, two-polarisation witnesses for round 1967."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Z = np.diag([1, -1])
PHI = I.flatten() / math.sqrt(2)


def choi(kraus):
    state = np.zeros((4, 4), dtype=complex)
    for operator in kraus:
        ket = np.kron(I, operator) @ PHI
        state += np.outer(ket, ket.conj())
    return state


def readout(ensemble):
    throughput = z_sum = x_sum = 0.0
    for a, b, kraus in ensemble:
        state = choi(kraus)
        throughput += np.trace(state).real / 4
        z_sum += np.trace(state @ np.kron(Z, Z)).real / 4
        x_sum += (-1)**(a+b) * np.trace(state @ np.kron(X, X)).real / 4
    return {"success": throughput, "Cz": z_sum/throughput,
            "Cxx_tag": x_sum/throughput, "W": (z_sum+x_sum)/throughput}


def channels(contrast, mode, throughput):
    same = (1+contrast)/2
    bit_noise = [math.sqrt(same)*I, math.sqrt(1-same)*X]
    projectors = [np.diag([1, 0]), np.diag([0, 1])]
    output = []
    for a in range(2):
        for b in range(2):
            phase = np.linalg.matrix_power(Z, a if mode == "one_address" else a+b)
            ops = [op @ phase for op in bit_noise]
            if mode == "replace_after_Z":
                ops = [op @ projector for op in ops for projector in projectors]
            output.append((a, b, [math.sqrt(throughput)*op for op in ops]))
    return readout(output)


def compute(source):
    spin = source["spin_sample"]
    contrast, error = spin["contrast_p_phonon_s"][-1]
    trial = source["illustration_only"]
    throughput = trial["return_probability"]
    replacement = min(1., trial["alarm_probability_upper"] /
                      (trial["alarm_sensitivity_lower"] * throughput))
    observed_x = trial["target_secret_phase_contrast"]
    models = {mode: channels(contrast, mode, throughput) for mode in
              ("both_addresses", "replace_after_Z", "one_address")}
    assert np.isclose(models["both_addresses"]["W"], 1+contrast)
    assert np.isclose(models["replace_after_Z"]["Cxx_tag"], 0)
    assert np.isclose(models["one_address"]["Cxx_tag"], 0)
    assert all(np.isclose(v["Cz"], contrast) for v in models.values())
    # The norm of the two-axis Bell witness is 2. Separable bound is 1.
    operator = np.kron(X, X)+np.kron(Z, Z)
    assert np.isclose(np.linalg.eigvalsh(operator)[-1], 2)
    assert np.isclose(choi([np.diag([1, 0]), np.diag([0, 1])]).trace(), 1)
    angles = [math.pi+x for x in trial["common_phase_errors_rad"]]
    fourier = sum((-1)**(a+b)*np.exp(1j*(a*angles[0]+b*angles[1]))
                  for a in range(2) for b in range(2))/4
    assert np.isclose(abs(fourier), math.prod(abs(math.sin(v/2)) for v in angles))
    return {
        "published_equal_weight_mean_co_fractions": [
            [(1+f)/2, e/2] for f, e in spin["contrast_p_phonon_s"]],
        "needed_Cxx_if_same_denominator_at_central_value": 1-contrast,
        "needed_Cxx_if_Cz_lower_by_two_printed_errors": 1-contrast+2*error,
        "explicit_channels_equal_helicity_and_brightness": models,
        "design_example_not_experiment": {
            "replacement_upper_conditional": replacement,
            "role_and_quantum_weight_lower": max(0., contrast+observed_x-1),
            "joint_weight_after_replacement_budget": max(0., contrast+observed_x-1-replacement),
            "Bell_overlap_lower_after_known_sign_correction": (contrast+observed_x)/2,
            "phase_errors_modulus_retention": abs(fourier),
            "phase_errors_in_phase_retention": fourier.real
        }
    }


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(v) for key, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return round(float(value), 12) or 0.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = rounded(compute(json.loads((HERE/"inputs.json").read_bytes())))
    payload = (json.dumps(result, indent=2)+"\n").encode()
    path = HERE/"results.json"
    if check:
        assert path.read_bytes() == payload, "1967 result mismatch"
    else:
        path.write_bytes(payload)
    print("1967 verified", hashlib.sha256(payload).hexdigest()[:12])
