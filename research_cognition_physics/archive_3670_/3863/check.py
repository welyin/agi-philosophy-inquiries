"""Generate the latch field from calibrated spatial modes and test source transmission."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def read(relative):
    return json.loads((HERE / relative).read_text(encoding="utf-8"))


def fmt(x):
    return np.asarray(x).round(9).tolist()


def calculate(data):
    p = read(data["prior_source_settings"])["proposal"]
    base, lam = p["base_latch_gap_over_h_Hz"], p["field_step_over_h_Hz"]
    J = p["source_hopping_over_h_Hz"]
    transmission = runpy.run_path(str(HERE / data["prior_source_model"]))["transmission"]
    hist = read(data["observed_position_source"])["three_published_windows"][data["experimental_readout_window"]]
    shell_probs = np.asarray(hist["level_weights_including_vacuum"], dtype=float)
    shell_probs /= shell_probs.sum()
    num_sites = data["sites"]
    u = np.arange(num_sites) - (num_sites-1)/2
    c = (u[:-1] + u[1:])/2
    assert np.array_equal(c*c, np.array([16, 9, 4, 1, 0, 1, 4, 9, 16]))
    assert np.array_equal(hist["levels_W_over_step"], np.unique(c*c))
    masks = np.array([b for b in range(1 << 9) if not b & (b << 1)])
    d = (masks[:, None] >> np.arange(9)) & 1
    D = d.sum(axis=1)
    d_pad = np.pad(d, ((0, 0), (1, 1)))
    nminus1 = d_pad[:, 1:] - d_pad[:, :-1]
    target = d @ (c*c)
    direct_v = -u**3/3 + u/12
    assert np.array_equal(nminus1 @ direct_v, target)
    low = D <= 1

    k = 2*np.pi*np.arange(1, 5) / data["fourier_period_in_lattice_spacings"]
    harmonics = np.cos(np.outer(c, k))
    const = (c*c).mean()
    coeff = 2*(c*c) @ harmonics / len(c)
    assert np.allclose(coeff, (-1.)**np.arange(1, 5)*np.cos(k/2)/np.sin(k/2)**2)
    fitted = const + harmonics @ coeff
    b = -coeff/(2*np.sin(k/2))
    exact_v = -const*u + np.sin(np.outer(u, k)) @ b
    assert np.allclose(fitted, c*c) and np.allclose(exact_v, direct_v)
    assert np.max(abs(nminus1 @ exact_v - target)) < 1e-12
    # Reuse the exact initial packet, dispersion and source-interface scattering law.
    x = np.arange(-p["half_chain_sites"], p["half_chain_sites"]+1)
    packet = np.exp(-((x-p["gaussian_center_site"])/(2*p["gaussian_rms_sites"]))**2 + 1j*p["incident_k"]*x)
    packet[x>0] = 0
    packet /= np.linalg.norm(packet)
    fft_size = 16384
    spec = abs(np.fft.fft(packet, n=fft_size))**2 / fft_size
    momenta = 2*np.pi*np.fft.fftfreq(fft_size)
    source_energies = -2*J*np.cos(momenta)

    def source(q):
        shell = q[4:]
        assert np.allclose(shell, q[4::-1])
        gaps = base + lam*shell
        T = np.array([spec @ np.where(momenta > 0, transmission(source_energies, g, J), 0)
                      for g in gaps])
        return {
            "bin_gaps_Hz": fmt(gaps),
            "far_transmission": fmt(T[-1]),
            "bin_transmission": fmt(T),
            "weighted_latch_probability": fmt(shell_probs @ T),
            "weighted_source_loss_over_h_Hz": fmt(shell_probs @ (gaps*T)),
            "weighted_position_part_over_h_Hz": fmt(shell_probs @ (lam*shell*T)),
        }

    parity = (1 - np.cos(np.pi*c))/2
    assert np.allclose(parity[[4,5]], [0,1])
    even_odd_best = np.where(c % 2 == 0, 8., 5.)
    error_coefficient = (c*c)*(c*c-1)/12
    maximum = float((d @ error_coefficient).max())
    assert maximum == 42 and np.max((d @ error_coefficient)[low]) == 20
    modes = {}
    for s in data["long_wave_radians_per_site"]:
        A = 1/(2*np.sin(s/2)**2)
        B = A / (2*np.sin(s/2))
        q = (np.sin(s*c/2)/np.sin(s/2))**2
        v = -A*u + B*np.sin(s*u)
        assert np.max(abs(q + np.diff(v))) < 2e-11
        error = target - d @ q
        assert np.min(error) > -1e-12 and np.max(error) <= maximum*s*s + 1e-10
        modes[str(s)] = {
            "period_sites": fmt(2*np.pi/s),
            "slope_Hz_per_site": fmt(lam*A),
            "sine_site_amplitude_Hz": fmt(lam*B),
            "ten_atom_DC_for_nonnegative_single_sine_Hz": fmt(num_sites*lam*B),
            "max_single_pair_shape_error_Hz": fmt(lam*error[low].max()),
            "max_89_state_shape_error_Hz": fmt(lam*error.max()),
            "analytic_single_and_all_upper_Hz": fmt(lam*s*s*np.array([20,maximum])),
            "source": source(q),
        }
    def tolerances(s, cap, coefficient):
        A_hz = lam/(2*np.sin(s/2)**2)
        remain = data["example_gap_tolerance_Hz"] - lam * coefficient * s**2
        # Common sufficient budget for gradient fractional error, fringe fractional
        # error, phase and wave number. Affects at most cap excited links.
        return {"analytic_shape_budget_Hz": fmt(lam*coefficient*s*s),
                "remaining_hardware_budget_Hz": fmt(remain),
                "upper_sum_of_relative_and_phase_errors": float(remain/(cap*A_hz))}
    exact = source(fitted)
    prev = read(data["prior_source_results"])["two_material_preparations"][data["experimental_readout_window"]]
    assert abs(exact["weighted_source_loss_over_h_Hz"]-prev["all_launch_energy_from_source_over_h_Hz"]) < 1e-6
    return {
        "all_patterns_and_single_or_empty": [len(d), int(low.sum())],
        "rank_linear_and_staggered": int(np.linalg.matrix_rank(np.stack([c**0, np.cos(np.pi*c)]))),
        "best_uniform_fit_available_controls_error_in_q": fmt(np.max(abs(c*c-even_odd_best))),
        "same_two_calibrations_parity_model": source(parity),
        "cosine_dc_and_four_coefficients_dimensionless": fmt([const, *coeff]),
        "exact_physical_slope_Hz_per_site_and_four_site_amplitudes_Hz": fmt([lam*const, *(lam*b)]),
        "ten_atom_DC_if_each_sine_is_one_nonnegative_intensity_Hz": fmt(num_sites*lam*sum(abs(b))),
        "exact_site_potential_Hz": fmt(lam*exact_v),
        "exact_max_abs_sector_shape_error_Hz": fmt(lam*np.max(abs(nminus1 @ exact_v-target))),
        "exact_profile_source": exact,
        "long_wave": modes,
        "tolerance_budget_single": tolerances(data["single_pair_error_budget_example_s"], 1, 20),
        "tolerance_budget_89": tolerances(data["full_constraint_error_budget_example_s"], 5, 42),
        "max_Q_in_89": int(target.max()),
        "states_with_incident_band_center_blocked_for_exact_Q": int(np.sum(base + lam*target >= 2*J)),
        "dmd_observation": "Addressing and flattening exist in Zhang et al.; conditional spatial transfer functions and light offsets of the proposed device have not been measured.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(read("inputs.json"))
    if args.write:
        (HERE/"results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    else:
        assert result == read("results.json")
    print("3863 verified: exact 4-mode synthesis, 89 source gaps, 5 long-wave alternatives")
