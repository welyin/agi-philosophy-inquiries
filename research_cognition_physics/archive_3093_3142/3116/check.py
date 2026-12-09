"""A neutral two-site cell, mechanical spring, capacitor, controller and retained partner."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I2 = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])


def propagate(hamiltonian, time, state):
    energy, vectors = np.linalg.eigh(hamiltonian)
    return vectors @ (np.exp(-1j * time * energy)[:, None] * (vectors.T.conj() @ state))


def free_energy(x, plate_charge, b, hop, spring, d, cap):
    separation = x * I2 - b * Z
    field_storage = plate_charge * I2 - d * separation
    h = (-hop * X + spring / 2 * (separation @ separation)
         + field_storage @ field_storage / (2 * cap))
    return np.linalg.eigvalsh(h)[0]


def controller_test(data, b, hop, spring, d, cap, stiffness):
    charge = data["charge"]
    y = np.diag(data["controller_positions"])
    size = len(y)
    unit = np.eye(size * 2)
    coord = np.kron(y, I2)
    site = np.kron(np.eye(size), Z)
    drive = np.diag(np.ones(size-1), 1)
    common = -data["controller_hopping"] * np.kron(drive + drive.T, I2)
    common -= hop * np.kron(np.eye(size), X)
    capacitor_stiffness = d ** 2 / cap
    compensation = stiffness * spring / capacitor_stiffness

    def h(x, free_charge):
        separation = x - b * site
        stored = free_charge - d * separation
        return common + spring / 2 * separation @ separation + stored @ stored / (2 * cap)

    empty = np.zeros_like(unit)
    source = -cap * stiffness * coord / d
    bare_a = h(coord, empty)
    balanced_a = bare_a + compensation * coord @ coord / 2
    mode_b = h(empty, source)
    np.testing.assert_allclose(balanced_a, mode_b, atol=2e-14)
    dipole_a = charge * (coord - b * site)
    step = 1e-5
    force_b = -(h(step * unit, source) - h(-step * unit, source)) / (2 * step)
    np.testing.assert_allclose(force_b, -stiffness / charge * dipole_a, atol=2e-10)

    # Column index is a physical two-state partner untouched by either implementation.
    initial = np.zeros((2 * size, 2), dtype=complex)
    initial[0, 0], initial[-1, 1], initial[2, 0] = 1., 1j, .7j
    initial /= np.linalg.norm(initial)
    time = data["controller_time"]
    state_a, state_b, unbalanced = (propagate(hmat, time, initial)
                                     for hmat in (balanced_a, mode_b, bare_a))
    fidelity = abs(np.vdot(state_a, state_b)) ** 2
    assert abs(fidelity-1) < 1e-12
    other = abs(np.vdot(unbalanced, state_b)) ** 2
    assert other < .99
    np.testing.assert_allclose(state_b.T.conj() @ state_b, initial.T.conj() @ initial,
                               atol=1e-13)
    initial_energy = np.vdot(initial, mode_b @ initial).real
    np.testing.assert_allclose(np.vdot(state_b, mode_b @ state_b).real, initial_energy)
    mean_dipole = np.vdot(state_a, dipole_a @ state_a).real
    mean_force = np.vdot(state_b, force_b @ state_b).real
    np.testing.assert_allclose(mean_force, -stiffness / charge * mean_dipole, atol=2e-10)
    return {"positive_compensation_stiffness": compensation, "time": time,
            "balanced_joint_fidelity": round(fidelity, 12),
            "joint_fidelity_if_compensation_omitted": round(other, 10),
            "mean_dipole_on_displacement_run": round(mean_dipole, 10),
            "mean_force_on_electrical_run": round(mean_force, 10),
            "total_energy_including_controller": round(initial_energy, 10)}


def finite_window(ratio, data, b, hop, ktotal):
    charge = data["charge"]
    amp = data["finite_drive_amplitude"]
    omega_e = 2 * hop
    omega = ratio * omega_e
    duration = data["window_in_electronic_periods"] * 2 * np.pi / omega_e
    steps = data["midpoint_steps"]
    dt = duration / steps
    state = np.ones(2, complex) / np.sqrt(2)
    times = np.arange(steps+1) * dt
    force = []
    for idx, time in enumerate(times):
        sign_mean = abs(state[0])**2 - abs(state[1])**2
        force.append(charge * amp * np.cos(omega*time) + ktotal * b * sign_mean)
        if idx == steps:
            break
        hz = charge * b * amp * np.cos(omega*(time + dt/2))
        norm = np.hypot(hop, hz)
        acted = -hop * state[::-1] + hz * np.array([state[0], -state[1]])
        state = np.cos(dt*norm)*state - 1j*np.sin(dt*norm)/norm * acted
    drive = np.cos(omega*times)
    weights = np.ones(steps+1)
    weights[[0, -1]] = .5
    observed = (2 / steps) * np.dot(weights * drive, force) / amp
    predicted = charge * (1 - ktotal * b*b / (hop*(1-ratio**2)))
    assert abs(observed-predicted) < 2e-5
    return {"drive_electronic_frequency_ratio": ratio, "linear_signed_coefficient": round(predicted,10),
            "finite_drive_demodulated_force_per_field": round(observed,9), "window": duration}


def run(data):
    q, b, hop = (data[k] for k in ("charge","half_separation","tunneling"))
    spring, cap = data["mechanical_stiffness"], data["capacitance"]
    d = q / data["plate_spacing"]
    ktotal = spring + d*d/cap
    g = ktotal*b*b/hop
    z = q*(1-g)
    step = 2e-4
    # Independent static energy calculation with the capacitor included before differentiation.
    def energy(x, field):
        return free_energy(x, cap*q*field/d, b, hop, spring, d, cap)
    mixed = -(energy(step,step) - energy(step,-step) - energy(-step,step)
              + energy(-step,-step))/(4*step**2)
    np.testing.assert_allclose(mixed, z, atol=1e-7)
    zero_ratio = math.sqrt(z/q)
    pulse_tests = [finite_window(ratio, data, b, hop, ktotal)
                   for ratio in (zero_ratio, data["comparison_frequency_ratio"])]
    # Same unstrained cell (including every electrical control) for these two different mounts.
    shape_reads = []
    for beta in data["strain_laws"]:
        def gap(strain):
            h = ktotal*(b*(1+strain))**2*I2/2 - hop*np.exp(-beta*strain)*X
            return np.diff(np.linalg.eigvalsh(h))[0]
        force_difference = -(gap(step) - gap(-step))/(2*step)
        np.testing.assert_allclose(force_difference, 2*beta*hop, rtol=1e-7)
        shape_reads.append({"logarithmic_tunnel_slope_magnitude": beta,
                            "strain_force_difference_upper_minus_lower": 2*beta*hop})
    return {"whole_cell_translation_dipole_derivative": 0, "total_internal_stiffness": ktotal,
            "static_effective_charge": z, "static_finite_difference": round(mixed,7),
            "electronic_line": 2*hop, "predicted_force_and_current_zero_frequency": 2*hop*zero_ratio,
            "pulse_tests": pulse_tests, "autonomous_matched_drives":
            controller_test(data,b,hop,spring,d,cap,ktotal), "strain_tests": shape_reads}

def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
