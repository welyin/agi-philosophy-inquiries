"""Calorimetry and independent mechanical readout on the same four-spin sector."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def exchange_device(source):
    spec = spec_from_file_location("original_four_spin_device", HERE / source)
    tree = module_from_spec(spec)
    spec.loader.exec_module(tree)
    code, (swap12, swap23) = tree.material()
    z = swap12
    x = (2 * swap23 + swap12) / np.sqrt(3)
    np.testing.assert_allclose(code.T @ (x @ z + z @ x) @ code, 0, atol=2e-14)
    np.testing.assert_allclose(code.T @ x @ x @ code, np.eye(2), atol=2e-14)
    return code, z, x


def resonant_heat(code, z, x, gap, beta_gap, angle):
    """Resolve both signed changes of a separately thermalized resonant receiver."""
    h = gap * (np.cos(angle) * z + np.sin(angle) * x) / 2
    energies, logical = np.linalg.eigh(code.T @ h @ code)
    _, initial = np.linalg.eigh(code.T @ (gap * z / 2) @ code)
    np.testing.assert_allclose(energies, [-gap / 2, gap / 2], atol=1e-13)
    thermal = np.exp(-beta_gap * energies / gap)
    thermal /= thermal.sum()
    original_spin_density = (code @ initial * thermal) @ (code @ initial).T
    final_basis = code @ logical
    incoming = final_basis.T @ original_spin_density @ final_basis
    swap = np.eye(4).reshape(2, 2, 4).swapaxes(0, 1).reshape(4, 4)
    events = np.zeros((2, 2))
    for j, blank in enumerate(np.eye(2)):
        before = np.kron(incoming, thermal[j] * np.outer(blank, blank))
        after = (swap @ before @ swap.T).reshape(2, 2, 2, 2)
        events[j] = np.diag(np.trace(after, axis1=0, axis2=2))
    np.testing.assert_allclose(events.sum(), 1., atol=2e-14)
    heat = gap * (events[0, 1] - events[1, 0])
    work = np.trace(original_spin_density @ (h - gap * z / 2))
    np.testing.assert_allclose(work, heat, atol=2e-14)
    return float(heat), events


def mechanical_readout(slope, gap, omega0, polarization, spring, inertia, probes):
    # Perturbations are displacement, velocity, and the two transverse Bloch components.
    spin_stiffness = gap * polarization * slope**2 / 2
    generator = np.array([[0, 1, 0, 0],
                          [-(spring + spin_stiffness) / inertia, 0, -gap*slope/(2*inertia), 0],
                          [0, 0, 0, -omega0],
                          [omega0*polarization*slope, 0, omega0, 0]])
    eigen = np.linalg.eigvals(generator)
    np.testing.assert_allclose(eigen.real, 0., atol=2e-12)
    modes = np.sort(eigen.imag[eigen.imag > 0])
    forces = []
    for r in probes:
        response = np.linalg.solve(1j*r*omega0*np.eye(2) - generator[2:, 2:], generator[2:, 0])
        force = -gap*slope*(response[0] + polarization*slope)/2
        np.testing.assert_allclose(force.imag, 0., atol=1e-12)
        forces.append(float(force.real))
    return modes, np.array(forces)


def numbers(values):
    return np.round(values, 12).tolist()


def run():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    code, z, x = exchange_device(cfg["four_spin_material"])
    gap, beta_gap = cfg["gap"], cfg["beta_gap"]
    omega0 = gap / cfg["hbar"]
    b, a = cfg["angle_per_displacement"], cfg["actual_clamp_step"]
    inertia, spring = cfg["bare_inertia"], cfg["bare_spring"]
    probes = np.array(cfg["probe_frequencies_relative_to_gap"])
    polarization = np.tanh(beta_gap / 2)

    def heat(theta):
        return resonant_heat(code, z, x, gap, beta_gap, theta)[0]

    clamp = np.array([heat(b*a), heat(2*b*a)])
    inferred_b = 2*np.arccos(np.sqrt(clamp[1]/(4*clamp[0]))) / abs(a)
    curvature = clamp[0]*inferred_b**2/(2*np.sin(inferred_b*a/2)**2)
    mass = curvature / omega0**2
    modes, forces = mechanical_readout(b, gap, omega0, polarization, spring, inertia, probes)
    sum_squared = omega0**2 + spring/inertia + curvature/inertia
    forecast = np.sqrt(np.sort(np.roots([1, -sum_squared, spring*omega0**2/inertia])))
    np.testing.assert_allclose(forecast, modes, atol=2e-12)
    np.testing.assert_allclose(curvature*probes**2/(1-probes**2), forces, atol=2e-12)

    eta = cfg["alternative_profile_coefficient"]
    def curved(q):
        return b*q + eta*q*(q-a)*(q-2*a)

    changed_b = b + 2*eta*a*a
    np.testing.assert_allclose([heat(curved(a)), heat(curved(2*a))], clamp, atol=2e-14)
    changed_modes, _ = mechanical_readout(changed_b, gap, omega0, polarization, spring, inertia, probes)
    assert np.max(abs(changed_modes - modes)) > .03
    uncoupled, uncoupled_force = mechanical_readout(0., gap, omega0, polarization, spring, inertia, probes)
    np.testing.assert_allclose(uncoupled_force, 0.)
    # An actual small-displacement heat measurement distinguishes the two textures.
    delta = 1e-3
    numerical_difference = (heat(curved(delta)) + heat(curved(-delta))) / delta**2 - 2*heat(b*delta)/delta**2
    expected_difference = gap*polarization*(changed_b**2-b**2)/2
    np.testing.assert_allclose(numerical_difference, expected_difference, atol=1e-5)
    _, receipts = resonant_heat(code, z, x, gap, beta_gap, b*a)
    return {"round": 2278, "signed_heat_at_a_and_2a": numbers(clamp),
            "initial_final_receiver_probabilities_at_a": numbers(receipts),
            "inferred_abs_angle_gradient": round(float(inferred_b), 12),
            "heat_curvature": round(float(curvature), 12),
            "predicted_induced_inertia": round(float(mass), 12),
            "predicted_mechanical_frequencies": numbers(forecast),
            "mechanical_frequencies_from_generator": numbers(modes),
            "force_per_displacement_at_probe_frequencies": numbers(forces),
            "nonlinear_competitor_mass": round(float(mass*(changed_b/b)**2), 12),
            "nonlinear_competitor_mechanical_frequencies": numbers(changed_modes),
            "constant_texture_mechanical_frequencies": numbers(uncoupled),
            "small_clamp_curvature_difference": round(float(numerical_difference), 8)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = HERE / "results.json"
    if args.check:
        assert json.loads(path.read_bytes()) == result
    else:
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("2278", sha256(path.read_bytes()).hexdigest()[:12])


if __name__ == "__main__":
    main()
