"""State-independent eight-quantum transfer on the named six-spin code."""
import argparse
from hashlib import sha256
import json
from math import acos, pi, sqrt
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent


def spin_swap(i, j):
    return np.eye(64).reshape((2,) * 6 + (64,)).swapaxes(i, j).reshape(64, 64)


def jump(generator, duration):
    """Full two-tag Hamiltonian, equal bare energy, g=1, daughter block zero."""
    eye = np.eye(3)
    matrix = np.block([[generator, eye], [eye, np.zeros((3, 3))]])
    values, vectors = np.linalg.eigh(matrix)
    propagator = (vectors * np.exp(-1j*duration*values)) @ vectors.conj().T
    np.testing.assert_allclose(propagator.conj().T @ propagator, np.eye(6), atol=1e-13)
    return propagator[3:, :3]


def calc():
    old = runpy.run_path(str(STAGE / "../archive_2268_2304/2283/check.py"))
    old_motion = runpy.run_path(str(STAGE / "2314/independent_check.py"))
    code = old["physical_basis"]()[:, 1:4]
    full_axes = [-spin_swap(0, 1),
                 spin_swap(0, 2) @ spin_swap(1, 3),
                 spin_swap(2, 4) @ spin_swap(3, 5)]
    axes = []
    for physical in full_axes:
        small = code.conj().T @ physical @ code
        np.testing.assert_allclose(physical @ code, code @ small, atol=1e-13)
        np.testing.assert_allclose(small @ small, np.eye(3), atol=1e-13)
        axes.append(small)
    assert len(axes) == 3
    dims = [old["traceless_lie_dimension"](axes[:count]) for count in (1, 2, 3)]
    assert dims == [1, 4, 8]

    # At the positive-success identity duration the internal angle is pi.
    initial_test_time = pi
    base_probability = np.sin(sqrt(2)*initial_test_time)**2 / 2
    case_times = (initial_test_time, initial_test_time - 0.1, initial_test_time + 0.1)
    for axis in axes:
        for t in case_times:
            rate_amplitude = -1j * np.sin(sqrt(2)*t) / sqrt(2)
            ideal = np.cos(t)*np.eye(3) - 1j*np.sin(t)*axis
            np.testing.assert_allclose(jump(2*axis, t), rate_amplitude * ideal, atol=1e-13)

    balanced = old_motion["balanced"]
    pre, post = balanced(8), balanced(16)
    archive = json.loads((STAGE / "2314/independent_results.json").read_bytes())
    assert archive["same_initial_tag_j_W_R_H"] == [3, 1, 2, 14, 0]
    transport = []
    for k in (4, 5, 7):
        ready = abs(pre[k, 6]*post[k+8, 14])**2
        transport.append({"lower_R": k, "pre_and_post_route": round(float(ready), 12),
                          "identity_branch": round(float(base_probability * ready), 12)})
        assert ready > 0

    # Two distinct Rabi frequencies with an exact, nonzero rate crossing.
    detuned = np.diag([2*sqrt(3), -2*sqrt(3), 4*sqrt(2)])
    crossing = jump(detuned, acos(0.25))
    np.testing.assert_allclose(crossing.conj().T @ crossing,
                               15/256*np.eye(3), atol=1e-13)
    held_out = jump(detuned, pi/4)
    probs = np.array([1/4, 1/4, 1/18])
    np.testing.assert_allclose(held_out.conj().T @ held_out, np.diag(probs), atol=1e-13)
    pair_return = (np.sqrt(probs[0]) + np.sqrt(probs[2]))**2 / (2*(probs[0] + probs[2]))
    return {
        "round": 2316,
        "energy_quanta_of_actual_emission": 8,
        "parent_only_two_and_three_axis_dimensions": dims,
        "identity_jump_at_g_t_pi": round(float(base_probability), 12),
        "closed_visible_routes": transport,
        "misleading_single_time": {"g_t": "acos(1/4)", "probability_all_inputs": "15/256"},
        "heldout_g_t": "pi/4",
        "heldout_probability_by_six_spin_code_address": ["1/4", "1/4", "1/18"],
        "max_phase_corrected_pair_return_conditional_on_jump": round(float(pair_return), 12),
        "max_unconditional_exact_extra_filtered_probability": "1/18",
        "uses_extra_material_detunings": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = (json.dumps(calc(), indent=2, allow_nan=False) + "\n").encode()
    destination = HERE / "independent_results.json"
    if parser.parse_args().check:
        if destination.read_bytes() != result:
            raise SystemExit("2316 independent replay mismatch")
    else:
        with destination.open("xb") as file:
            file.write(result)
    print("2316 independent", sha256(result).hexdigest()[:12])
