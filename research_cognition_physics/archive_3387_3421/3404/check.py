"""Two mobile emitters coupled to the same four calibrated recoil modes."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def microscopic(position, directions, probabilities, coupling, signs):
    phase = directions @ position / 2
    rows = coupling * np.sqrt(probabilities) * np.array([
        np.exp(-1j * phase), signs * np.exp(1j * phase)
    ])
    hamiltonian = np.zeros((6, 6), dtype=complex)
    hamiltonian[:2, 2:] = rows
    hamiltonian[2:, :2] = rows.conj().T
    energies, states = np.linalg.eigh(hamiltonian)
    derivatives = []
    for wave_component in directions.T:
        corner = rows * (0.5j * np.array([[-1], [1]]) * wave_component)
        derivative = np.zeros_like(hamiltonian)
        derivative[:2, 2:] = corner
        derivative[2:, :2] = corner.conj().T
        derivatives.append(derivative)
    force = [-np.vdot(states[:, 0], op @ states[:, 0]).real for op in derivatives]
    return energies, np.array(force)


def even_branch(position, weights, coupling):
    b = coupling * np.sqrt(2 * weights) * np.cos(position / 2)
    db = -coupling * np.sqrt(2 * weights) * np.sin(position / 2) / 2
    frequency = np.linalg.norm(b)
    bright = b / frequency
    dark = np.array([-bright[1], bright[0]])
    transition = dark * db
    contact = np.diag(b * bright / 4)
    curvature = contact - np.outer(transition, transition) / frequency
    return frequency, bright * db, curvature, contact, transition


def measurements(params):
    directions = np.array(params["directions"])
    probabilities = np.array(params["single_emitter_conditional_recoil_probabilities"])
    weights = np.sum(probabilities[:, None] * directions**2, axis=0)
    coupling = params["single_emitter_rabi_amplitude"]
    kt = np.diag(params["relative_spring_constants"])
    mass = params["relative_mass"]
    identity = np.ones(4)
    alternative = np.array(params["competing_second_emitter_mode_signs"])
    reference = np.pi * np.array(params["two_emitter_phase_reference_R_in_pi"])
    natural = np.pi * np.array(params["unloaded_separation_R_in_pi"])
    positions = [natural, *(np.pi * np.array(params["held_out_R_in_pi"]))]
    predictions = []
    for position in positions:
        energies, force = microscopic(position, directions, probabilities, coupling, identity)
        overlap = weights @ np.cos(position)
        parity = 1 if overlap > 0 else -1
        expected_force = -coupling * parity * weights * np.sin(position) / (2*np.sqrt(1+abs(overlap)))
        assert np.allclose(force, expected_force, atol=1e-12)
        predictions.append(dict(R=position.tolist(), overlap=overlap,
                                lowest_atomic_parity=parity, energies=energies.tolist(),
                                force_on_emitter_2=force.tolist()))
    ref = {name: microscopic(reference, directions, probabilities, coupling, signs)[0].tolist()
           for name, signs in [("aligned", identity), ("phase_flipped_y", alternative)]}
    alt_energies, alt_force = microscopic(natural, directions, probabilities, coupling, alternative)
    assert np.allclose(alt_energies, predictions[0]["energies"])
    position = natural.copy()
    for _ in range(12):
        omega, force, curvature, _, _ = even_branch(position, weights, coupling)
        residual = kt @ (position - natural) - force
        if np.linalg.norm(residual) < 4e-15:
            break
        position -= np.linalg.solve(kt + curvature, residual)
    assert np.linalg.norm(kt @ (position-natural)-force) < 1e-13
    omega, force, curvature, contact, transition = even_branch(position, weights, coupling)
    static_freqs = np.sqrt(np.linalg.eigvalsh(kt+curvature)/mass)
    dyn = np.zeros((3,3))
    dyn[:2,:2] = (kt + contact) / mass
    dyn[:2,2] = dyn[2,:2] = np.sqrt(omega/mass) * transition
    dyn[2,2] = omega**2
    eig, vectors = np.linalg.eigh(dyn)
    oscillator_weights = vectors[:2,:]**2
    assert np.allclose(np.sum(oscillator_weights, axis=1), 1)
    assert np.allclose(np.linalg.inv(dyn)[:2,:2]/mass, np.linalg.inv(kt+curvature))
    # Independently extract the Hessian of the full six-level lowest eigenenergy.
    step = 2e-5
    for j in range(2):
        offset = step * np.eye(2)[j]
        right = microscopic(position+offset, directions, probabilities, coupling, identity)[1]
        left = microscopic(position-offset, directions, probabilities, coupling, identity)[1]
        assert np.allclose(curvature[:,j], -(right-left)/(2*step), atol=2e-10)
    sigma2 = 1/(2*np.sqrt(mass*np.diag(kt)))
    first_force = np.asarray(predictions[0]["force_on_emitter_2"])
    filtered_force = first_force * np.exp(-sigma2/8)
    eta = np.sqrt(2*(1-params["reference_overlap_magnitude_lower_bound_for_error_test"]))
    c0 = abs(predictions[0]["overlap"])
    dc = abs(weights*np.sin(natural))
    force_error = coupling/2 * ((eta*np.sqrt(weights) + 2*eta*dc/(c0-eta))/np.sqrt(1+c0-eta)
                                + eta*dc/(2*(1+c0-eta)**1.5))
    return {
        "single_atom_mean_photon_momentum": (probabilities @ directions).tolist(),
        "reference_spectra": ref, "clamped_positions": predictions,
        "same_workpoint_spectrum_competing_force": alt_force.tolist(),
        "reference_only_force_error_bound": force_error.tolist(),
        "loaded_R": position.tolist(), "loaded_displacement": (position-natural).tolist(),
        "loaded_spring_force_on_emitter_2": (-force).tolist(),
        "loaded_twice_even_Rabi_frequency": 2*omega,
        "bare_spring_frequencies": np.sqrt(np.diag(kt)/mass).tolist(),
        "spring_energy_at_equilibrium": (position-natural) @ kt @ (position-natural) / 2,
        "net_energy_change_to_equilibrium": -omega + (position-natural) @ kt @ (position-natural)/2
                                            - predictions[0]["energies"][0],
        "static_energy_only_frequencies": static_freqs.tolist(),
        "linear_dynamical_frequencies": np.sqrt(eig).tolist(),
        "x_y_mechanical_weights_by_pole": oscillator_weights.tolist(),
        "dark_line_bare_frequency_at_equilibrium": omega,
        "finite_packet_variances": sigma2.tolist(),
        "finite_packet_exact_initial_relative_momentum_rate": filtered_force.tolist(),
        "finite_packet_exact_initial_relative_acceleration": (filtered_force/mass).tolist()
    }


def equal(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(v, b[k]) for k, v in a.items())
    return np.allclose(a, b, atol=2e-12, rtol=2e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = measurements(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    path = HERE/"results.json"
    if args.check:
        saved = json.loads(path.read_text(encoding="utf8"))
        assert result.keys() == saved.keys()
        for key, value in result.items():
            if key == "clamped_positions":
                assert len(value) == len(saved[key]) and all(equal(a,b) for a,b in zip(value,saved[key]))
            else:
                assert equal(value, saved[key])
        print("3404 recoil, directional force, spring and dynamical response verified.")
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
