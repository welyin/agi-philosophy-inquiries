"""One physical swap of a six-state multiplet: heat, partner distinguishability and phase."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def colour_after(state):
    return np.trace(state.reshape(2, 3, 2, 3), axis1=0, axis2=2)


def direct_contact(state, bath, angle):
    dim = 6
    swap = np.eye(dim**2).reshape(dim, dim, dim, dim).transpose(1, 0, 2, 3).reshape(dim**2, dim**2)
    pulse = np.cos(angle)*np.eye(dim**2) - 1j*np.sin(angle)*swap
    after = pulse @ np.kron(state, bath) @ pulse.conj().T
    return np.trace(after.reshape(dim, dim, dim, dim), axis1=1, axis2=3)


def compact(value):
    if isinstance(value, dict):
        return {key: compact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [compact(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return 0.0 if abs(value) < 1e-11 else float(f"{value:.9g}")
    return value


def two_block_lie_rank(weights, programs):
    basis = []
    def admit(x):
        for _ in range(2):
            for b in basis:
                x = x - np.vdot(b, x).real*b
        norm = np.linalg.norm(x)
        if norm > 1e-9:
            basis.append(x/norm)
    for program in programs:
        traceless = program-np.eye(3)*np.trace(program)/3
        admit(-1j*np.kron(np.diag(weights), traceless))
    for i, current in enumerate(basis):
        for previous in basis[:i]:
            admit(current@previous-previous@current)
    return len(basis)


def run():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    data = json.loads((HERE / cfg["thermal_preparation"]).read_bytes())
    source = json.loads((HERE / cfg["program_source"]).read_bytes())
    spectrum = np.array([float(Fraction(s)) for s in cfg["program_spectrum"]])
    assert np.allclose(spectrum, source["source_probabilities"])
    populations = data["preparation"]
    cold, hot = [float(Fraction(populations[k])) for k in ("cold_population", "hot_population")]
    cold_motion = np.diag([1-cold, cold])
    bath = np.kron(np.diag([1-hot, hot]), np.diag(spectrum))
    gap = data["equation_of_state"]["gap"]
    high = np.kron(np.diag([0, 1]), np.eye(3))
    full_heat = (hot-cold)*gap
    assert abs(full_heat-data["actual_gate"]["1.0"]["cold_energy_gain"]) < 1e-11
    rails = np.eye(3)[cfg["occupied_colour_pair"]]
    held = [np.kron(cold_motion, np.outer(v, v)) for v in rails]
    heat_data = []
    for schedule in ([np.pi/4], [np.pi/7, np.pi/5, -np.pi/6], [np.pi/2]):
        states = held.copy()
        for pulse in schedule:
            states = [direct_contact(state, bath, pulse) for state in states]
        a = float(np.prod(np.cos(schedule)**2))
        d = np.abs(np.linalg.eigvalsh(colour_after(states[0]-states[1]))).sum()/2
        heat = gap*(np.trace(high @ states[0]).real - cold)
        assert abs(a-d) < 1e-12 and abs(heat/full_heat+d-1) < 1e-12
        thermal_weights = np.array([1-hot, hot])
        signal_bound = np.diag(cold_motion) @ np.sqrt(a*(thermal_weights**2+(1-thermal_weights**2)*a))
        heat_data.append({"cold_colour_distance": d, "heat_into_cold": heat, "heat_fraction": heat/full_heat,
                          "two_state_lower_bound_before_decoding": (1-a)/2,
                          "lower_bound_including_local_decoding_and_partner": 8*(1-signal_bound)/9})

    initial_ray = (rails[0]+rails[1])/np.sqrt(2)
    matrix = np.kron(cold_motion, np.outer(initial_ray, initial_ray))
    test_angle = 0.13
    c, s = np.cos(test_angle), np.sin(test_angle)
    expected = c*c*matrix+s*s*bath-1j*c*s*(bath@matrix-matrix@bath)
    assert np.allclose(expected, direct_contact(matrix, bath, test_angle))
    total_angle = cfg["total_angle_in_pi"]*np.pi
    i, j = cfg["occupied_colour_pair"]
    split = np.array([1-hot, hot])*(spectrum[i]-spectrum[j])
    limit = np.exp(-1j*total_angle*split)
    weights = np.diag(cold_motion)
    assert np.allclose(limit, [-1j, 1j])
    assert abs((weights @ limit).imag + 59/65) < 1e-12
    sigma, ray = np.diag(spectrum), np.ones((3, 3))/3
    two_programs = [sigma, ray]
    lie_ranks = [two_block_lie_rank(w, two_programs) for w in
                 ([1-hot, hot], [0.5, 0.5], [1.0, 0.0])]
    assert lie_ranks == [16, 8, 8]
    code = np.diag(np.exp(2j*np.pi*np.arange(3)/3))/3
    offdiagonal = [w*code for w in weights]
    retained = 1.0
    sequence = list(zip([0.43, -0.32, 0.71, 0.18], two_programs*2))
    for angle, program in sequence:
        c, s = np.cos(angle), np.sin(angle)
        for e, energy_weight in enumerate([1-hot, hot]):
            x = offdiagonal[e]
            offdiagonal[e] = c*c*x-1j*c*s*energy_weight*(program@x-x@program)
        retained *= c*c
    tagged_distance = np.linalg.svd(sum(offdiagonal), compute_uv=False).sum()
    energy_weights = np.array([1-hot, hot])
    sharper = weights @ np.sqrt(retained*(energy_weights**2+(1-energy_weights**2)*retained))
    assert tagged_distance <= sharper <= np.sqrt(retained) + 1e-12
    overlap = 0j
    for row, col in np.ndindex(3, 3):
        unit = np.zeros((3, 3), dtype=complex)
        unit[row, col] = 1
        target = np.kron(cold_motion, unit)
        for angle, program in sequence:
            target = direct_contact(target, np.kron(np.diag(energy_weights), program), angle)
        overlap += colour_after(target)[row, col]/9
    assert abs(overlap.imag) < 1e-12 and overlap.real <= (1+8*sharper)/9
    curve = []
    for count in cfg["orders_for_fixed_total_angle"]:
        angle = total_angle/count
        c, s = np.cos(angle), np.sin(angle)
        retained = np.exp(count*np.log1p(-s*s))
        contrast = weights @ np.exp(count*np.log1p(-s*s-1j*c*s*split))
        curve.append({"programs": count, "heat_fraction": 1-retained,
                      "twice_cold_colour_coherence": [contrast.real, contrast.imag]})
    return compact({"same_port_tradeoff": heat_data, "maximum_heat": full_heat,
                    "two_program_traceless_lie_ranks_unequal_equal_empty": lie_ranks,
                    "alternating_program_partner_test": {"output_distance": tagged_distance,
                        "sharper_upper": sharper, "heat_fraction": 1-retained,
                        "measured_identity_choi_overlap_in_model": overlap.real,
                        "any_fixed_unitary_half_diamond_error_lower": 8*(1-sharper)/9},
                    "weak_pulse_at_fixed_total_angle": curve,
                    "limiting_resolved_twice_coherence_imaginary": list(limit.imag),
                    "limiting_unresolved_twice_coherence_imaginary": (weights @ limit).imag})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    stored = HERE / "results.json"
    body = json.dumps(result, indent=2) + "\n"
    if parser.parse_args().check:
        assert result == json.loads(stored.read_bytes())
    else:
        stored.write_text(body, encoding="utf-8")
    print("1888 primary", hashlib.sha256(body.encode()).hexdigest()[:12])
