"""Test active and normally ordered spectra on the same paid, local quadrupole chain."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_bytes())


def rounded(value):
    output = np.asarray(value, dtype=float).round(9)
    return np.where(output == 0, 0.0, output).tolist()


def directions(angles):
    theta = 2*np.deg2rad(angles)
    return np.array([np.cos(theta), np.sin(theta)])


def chain(energies, hop):
    diagonal = np.diag(energies)
    edge = np.diag(np.full(len(energies)-1, hop), 1)
    return diagonal + edge + edge.T


def verify_tensor_contact():
    """Build all three local levels, then compare to the one-excitation generator."""
    sites = 3
    h = 0.12
    identity = np.eye(3)
    number = np.diag([0., 1., 1.])

    def local(op, site):
        factors = [identity]*sites
        factors[site] = op
        return np.kron(np.kron(factors[0], factors[1]), factors[2])

    count = sum(local(number, s) for s in range(sites))
    interaction = np.zeros_like(count)
    for polarization in (1, 2):
        lower = np.zeros((3, 3))
        lower[0, polarization] = 1
        for s in range(sites-1):
            term = local(lower.T, s) @ local(lower, s+1)
            interaction += h*(term + term.T)
    one = [pol*3**(sites-s-1) for s in range(sites) for pol in (1, 2)]
    actual = count + interaction
    np.testing.assert_allclose((count@actual-actual@count), 0, atol=1e-14)
    restricted = actual[np.ix_(one, one)]
    np.testing.assert_allclose(restricted, np.kron(chain(np.ones(sites), h), np.eye(2)))
    return rounded(np.linalg.eigvalsh(restricted))


def check_two_taps(energies, modes, populations, angles, source, reader):
    """Compare four single-count probabilities to the calibrated emission matrix."""
    modes = np.kron(modes, np.eye(2))
    all_levels = np.repeat(energies, 2)
    density = (modes*np.repeat(populations, 2))@modes.T
    time = 13.0
    propagator = (modes*np.exp(-1j*time*all_levels))@modes.T
    first, second = np.deg2rad(angles)
    records = []
    for incoming in source.T:
        left = np.zeros(len(all_levels))
        left[:2] = incoming
        after = np.eye(len(left)) - (1-np.cos(first))*np.outer(left, left)
        occupation = left@density@left
        for outgoing in reader.T:
            right = np.zeros_like(left)
            right[-2:] = outgoing
            # Rows of the linear map into the early and late storage registers.
            capture = np.stack((np.sin(first)*left, np.sin(second)*right@propagator@after))
            registers = capture@density@capture.conj().T
            def count(phase):
                row = np.array([1, np.exp(1j*phase)])/np.sqrt(2)
                return float((row@registers@row.conj()).real)
            cross = ((count(0)-count(np.pi)) + 1j*(count(-np.pi/2)-count(np.pi/2)))/2
            corrected = cross/(np.sin(first)*np.sin(second))
            corrected += (1-np.cos(first))*occupation*(right@propagator@left)
            np.testing.assert_allclose(corrected, right@propagator@density@left, atol=1e-14)
            records.append([count(0), count(np.pi), count(-np.pi/2), count(np.pi/2)])
    return rounded(records)


def finite_series(cfg, gamma):
    n, hop = cfg["sites"], cfg["hopping_in_gap_units"]
    levels, v = np.linalg.eigh(chain(np.ones(n), hop))
    weights = v[0, :]*v[-1, :]
    source = directions(cfg["source_angles_degrees"])
    reader = directions(cfg["reader_angles_degrees"])
    overlap = reader.T@source
    gain_bound = np.linalg.norm(reader, 2)*np.linalg.norm(source, 2)
    beta = cfg["dimensionless_inverse_temperature"]
    boltzmann = np.exp(-beta*levels)
    population = boltzmann/(1+2*boltzmann.sum())

    length = cfg["window_length"]
    dt = cfg["time_step_in_inverse_gap"]
    t = np.arange(2*length-1)*dt
    w = np.convolve(np.ones(length)/length, np.ones(length)/length)
    evolution = np.exp(-1j*t[:, None]*levels)
    amplitude = evolution@weights
    noise = evolution@(weights*population)
    # Test the coupling current on the original source excitation.
    current_time = 13.0
    state = v@(v[0, :]*np.exp(-1j*current_time*levels))
    deriv = -1j*(chain(np.ones(n), hop)@state)
    directed_current = 2*hop*np.imag(state[1:].conj()*state[:-1])
    np.testing.assert_allclose(2*np.real(deriv*state.conj()),
                               np.r_[0., directed_current]-np.r_[directed_current, 0.],
                               atol=1e-12)
    halfwidth = cfg["band_halfwidth"]
    assert dt*max(abs(levels[-1]-levels[0]), 2*halfwidth) < np.pi
    suppressed = min(1., 1/(length*np.sin(dt*halfwidth/2))**2)
    off_band = gain_bound*suppressed
    tol = cfg["assumed_raw_quadrature_error"]
    systematic = cfg["assumed_additional_operator_error"]
    active_error = off_band + 2*np.sqrt(2)*tol/gamma + systematic
    tap_angles = cfg["early_and_late_tap_angles_degrees"]
    early, late = np.deg2rad(tap_angles)
    # Each signed quadrature of the unnormalized two-tap cross amplitude
    # and the early local population have absolute error at most tol.
    emission_entry_error = (np.sqrt(2)*tol/(np.sin(early)*np.sin(late))
                            + (1-np.cos(early))*(tol+(1+tol)*np.sqrt(2)*tol/gamma))
    thermal_error = (cfg["population_single_eigenvalue_upper_for_main_bounds"]*off_band
                     + 2*emission_entry_error + systematic)
    outputs, population_ranges = [], []
    for target in cfg["target_energies_in_gap_units"]:
        j = int(np.argmin(abs(levels-target)))
        assert abs(levels[j]-target) < 1e-12
        assert np.sum(abs(levels-target) < halfwidth) == 1  # two polarizations per level
        projected = weights[j]*overlap
        sample = w*np.exp(1j*t*target)
        estimated = (sample@amplitude)*overlap
        thermal = (sample@noise)*overlap
        assert np.linalg.norm(estimated-projected, 2) <= off_band
        assert np.linalg.norm(thermal-population[j]*projected, 2) <= off_band
        # Source/reader both at zero degrees for entry 00. Propagate declared
        # errors without assuming that the phases of numerator and denominator agree.
        signal, emission = abs(estimated[0, 0]), abs(thermal[0, 0])
        limits = [(emission-thermal_error)/(signal+active_error),
                  (emission+thermal_error)/(signal-active_error)]
        assert 0 < limits[0] < population[j] < limits[1] < 1
        population_ranges.append(limits)
        singular = np.linalg.svd(estimated, compute_uv=False)
        assert singular[-1] > active_error
        outputs.append({"pole_energy": rounded(target), "true_source_to_reader_residue": rounded(projected),
                        "estimated_singular_values": rounded(singular),
                        "certified_second_singular_value_lower_bound": rounded(singular[-1]-active_error),
                        "registered_eigenstate_probability": rounded(population[j]),
                        "conditional_probability_interval": rounded(limits)})
    ea, eb = cfg["target_energies_in_gap_units"]
    low, high = population_ranges
    beta_interval = [np.log(low[0]/high[1])/(eb-ea), np.log(low[1]/high[0])/(eb-ea)]
    assert beta_interval[0] < beta < beta_interval[1]

    # A stationary population perturbation splits one degenerate shell without
    # changing any shell totals or any active transfer.
    j = int(np.argmin(abs(levels-ea)))
    pop_gap = .4*population[j]
    changed = np.array([[population[j], pop_gap], [pop_gap, population[j]]])
    emission_matrix = weights[j]*reader.T@changed@source
    shell_difference = emission_matrix-population[j]*weights[j]*overlap
    recovered = np.linalg.solve(reader.T, emission_matrix)@np.linalg.inv(source)/weights[j]
    np.testing.assert_allclose(recovered, changed, atol=1e-12)
    all_scalar_floor = (abs(weights[j])*np.linalg.svd(reader, compute_uv=False)[-1]
                        *np.linalg.svd(source, compute_uv=False)[-1]*pop_gap)
    assert all_scalar_floor > active_error + thermal_error

    splitting = cfg["unresolved_splitting"]
    altered = np.exp(-1j*t*splitting)*amplitude
    split_difference = max(abs(altered-amplitude))*np.linalg.norm(
        np.outer(reader[1], source[1]), 2)
    # Equality of all finite observations is not required by this continuity bound.
    time_bound = t[-1]*splitting*gain_bound
    assert split_difference < time_bound
    return {"source_coherent_amplitude": rounded(gamma), "frequencies": rounded(levels),
            "two_tap_interferometer_probabilities_at_time_13": check_two_taps(
                levels, v, population, tap_angles, source, reader),
            "window_max_time": rounded(t[-1]), "normalized_time_weight": rounded(w.sum()),
            "active_error_bound": rounded(active_error), "thermal_error_bound": rounded(thermal_error),
            "bands": outputs, "inverse_temperature_interval_in_gap_units": rounded(beta_interval),
            "stationary_equal_energy_reconstructed_shell_density": rounded(recovered),
            "stationary_equal_energy_shell_eigenvalues": rounded(np.linalg.eigvalsh(recovered)),
            "distance_lower_bound_from_any_common_shell_population": rounded(all_scalar_floor),
            "change_of_polarization_resolved_emission_operator_norm": rounded(np.linalg.norm(shell_difference, 2)),
            "near_split_max_time_series_difference": rounded(split_difference),
            "near_split_time_series_difference_bound": rounded(time_bound),
            "on_site_population_at_time_13_for_paid_excited_branch": rounded(abs(state)**2),
            "directed_exchange_currents_at_time_13": rounded(directed_current)}


def calculate():
    cfg = read("inputs.json")
    source, shelf = read(cfg["source"]), read(cfg["shelf"])
    gap = shelf["resonant_contact"]["resonant_storage_gap"]
    np.testing.assert_allclose(source["paid_gap_in_original_Delta"], gap)
    np.testing.assert_allclose(source["stress_transition_matrix_in_paid_gap"], -np.eye(2))
    np.testing.assert_allclose(source["quadrupole_transition_matrix_in_hbar_over_omega"], np.eye(2))
    gamma = source["joint_energy_and_direction_coherence"]
    return {"round": 2328, "paid_gap_in_original_Delta": gap,
            "three_site_full_tensor_single_excitation_levels": verify_tensor_contact(),
            "five_site_observables": finite_series(cfg, gamma), "new_physical_measurement": False}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    raw = (json.dumps(calculate(), indent=2, allow_nan=False)+"\n").encode()
    dest = HERE/"results.json"
    if args.check:
        if raw != dest.read_bytes():
            raise ValueError("Round 2328 data mismatch")
    else:
        with dest.open("xb") as out:
            out.write(raw)
    print("2328", hashlib.sha256(raw).hexdigest()[:12])
