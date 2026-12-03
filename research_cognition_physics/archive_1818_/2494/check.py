"""Compare a scalar source, a boundary-corrected boost moment and independent optical area."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def packet(u, amplitude):
    t = np.maximum(0.0, 1.0 - u * u)
    phi = amplitude * t**4
    first = -8.0 * amplitude * u * t**3
    second = amplitude * (-8.0 * t**3 + 48.0 * u**2 * t**2)
    return phi * phi, 2.0 * phi * first, 2.0 * (first**2 + phi * second), first**2


def curvature(u, kappa, xi):
    q, _, q2, energy = packet(u, SPEC["amplitude"])
    coupling = 1.0 - kappa * xi * q
    assert np.min(coupling) > 0.0
    return kappa * (energy - xi * q2) / coupling


def propagate(u, kappa, xi):
    step = u[1] - u[0]
    nodes = -0.5 * curvature(u, kappa, xi)
    middle = -0.5 * curvature(0.5 * (u[:-1] + u[1:]), kappa, xi)
    state = np.empty((len(u), 2))
    state[0] = [SPEC["initial_data"]["B"], SPEC["initial_data"]["dBdu"]]
    for i, mid in enumerate(middle):
        b, velocity = state[i]
        acc1 = nodes[i] * b
        vel2 = velocity + 0.5 * step * acc1
        acc2 = mid * (b + 0.5 * step * velocity)
        vel3 = velocity + 0.5 * step * acc2
        acc3 = mid * (b + 0.5 * step * vel2)
        vel4 = velocity + step * acc3
        acc4 = nodes[i + 1] * (b + step * vel3)
        state[i + 1] = [b + step * (velocity + 2*vel2 + 2*vel3 + vel4)/6,
                        velocity + step * (acc1 + 2*acc2 + 2*acc3 + acc4)/6]
    assert np.min(state[:, 0]) > 0
    return state


def integrate(y, x):
    return float(np.sum((y[:-1] + y[1:]) * np.diff(x) * 0.5))


def optical_window(x, b, center, radius, material):
    q, q1, q2, energy = material
    t = (x-center)/radius
    d = np.maximum(0.0, 1.0 - t*t)
    w = d**6
    w1 = -12*t*d**5/radius
    w2 = (-12*d**5 + 120*t*t*d**4)/radius**2
    # Move both derivatives of the measured beam radius onto the smooth test function.
    y = -2 * integrate(w2*b, x)
    coeff_energy = integrate(w*b*energy, x)
    coeff_coupling = -integrate(b*(3*w*q2 + 4*w1*q1 + 2*w2*q), x)
    return [coeff_energy, coeff_coupling], y


def run(count):
    amp, kappa, xi = (SPEC[key] for key in ("amplitude", "kappa", "xi"))
    u = np.linspace(SPEC["initial_data"]["u"], SPEC["final_u"], count+1)
    material = packet(u, amp)
    q, _, _, energy = material
    true_beam = propagate(u, kappa, xi)[:, 0]
    minimal_beam = propagate(u, kappa, 0.0)[:, 0]
    calibration = [optical_window(u, true_beam, *window, material)
                   for window in SPEC["calibration_windows"]]
    matrix = np.array([row for row, _ in calibration])
    rhs = np.array([value for _, value in calibration])
    fitted_kappa, fitted_product = np.linalg.solve(matrix, rhs)
    fitted_xi = fitted_product / fitted_kappa
    x_test = SPEC["holdout_at"]
    assert all(x_test > center + radius for center, radius in SPEC["calibration_windows"])
    predicted = propagate(u, fitted_kappa, fitted_xi)[:, 0]

    # Use a separate integration mesh with the cut as an endpoint.
    a = SPEC["cut_a"]
    right = np.linspace(a, 1.0, count+1)
    q_cut = float(packet(np.array(a), amp)[0])
    _, _, q2_right, h_right = packet(right, amp)
    boost = integrate((right-a)*h_right, right)
    bare = integrate((right-a)*(h_right-xi*q2_right), right)
    assert abs(bare + xi*q_cut - boost) < 2e-7
    flat_energy = integrate(energy, u)
    q2_all = material[2]
    assert abs(integrate(energy-xi*q2_all,u) - flat_energy) < 1e-9

    def area(radii):
        return float(np.interp(x_test, u, radii**2))
    return {
        "kappa_from_two_windows": fitted_kappa,
        "xi_from_two_windows": fitted_xi,
        "design_condition_number": np.linalg.cond(matrix),
        "flat_pulse_energy_per_area": flat_energy,
        "flat_boost_without_2pi": boost,
        "improved_bulk_boost_without_edge_or_2pi": bare,
        "cut_edge_correction_without_2pi": xi*q_cut,
        "central_curvature_minimal": float(curvature(np.array(0.0), kappa, 0.0)),
        "central_curvature_nonminimal": float(curvature(np.array(0.0), kappa, xi)),
        "held_out_area_measured_in_simulation": area(true_beam),
        "held_out_area_predicted_from_calibration": area(predicted),
        "held_out_area_minimal_same_input": area(minimal_beam),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    fine = run(SPEC["grid_steps"])
    coarse = run(SPEC["grid_steps"]//2)
    assert max(abs(fine[k]-coarse[k]) for k in fine) < 3e-6
    assert abs(fine["kappa_from_two_windows"] - SPEC["kappa"]) < 4e-7
    assert abs(fine["xi_from_two_windows"] - SPEC["xi"]) < 4e-7
    assert abs(fine["held_out_area_measured_in_simulation"]-fine["held_out_area_predicted_from_calibration"]) < 3e-7
    assert abs(fine["held_out_area_minimal_same_input"]-fine["held_out_area_measured_in_simulation"]) > 1e-4
    result = {key: round(float(value), 8) for key, value in fine.items()}
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    target = HERE / "results.json"
    if args.check:
        assert target.read_text(encoding="utf-8") == payload
    else:
        target.write_text(payload, encoding="utf-8")
    print("2494", hashlib.sha256(payload.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()

