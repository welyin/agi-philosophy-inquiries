"""Joint Rb internal-state/momentum readout and a conditional Cs holdout."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def relative_acceleration(eta, lower_ratio):
    # eta = 2(r_high-r_low)/(r_high+r_low), signed orientation.
    return lower_ratio * eta / (1 - eta / 2)


def calculate():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    matter = {}
    for tag, frequency in cfg["frequency_Hz"].items():
        gap = cfg["h_J_s"] * frequency
        mass = cfg["approx_neutral_ground_mass_u"][tag] * cfg["u_kg_for_sensitivity"]
        total = mass * cfg["c_m_s"] ** 2 + gap
        matter[tag] = {"energy_gap_eV": gap / cfg["electronvolt_J"],
                       "upper_mass_gap_fraction": gap / total}
    fr = matter["Rb"]["upper_mass_gap_fraction"]
    fc = matter["Cs"]["upper_mass_gap_fraction"]
    data, clock = cfg["Rosi"], cfg["Guena"]
    eta, e_eta = data["state_resolved_eta"]
    slope, e_slope = clock["positive_solar_potential_ratio_slope"]
    # These are illustrative calibrated reference choices, not fitted inputs.
    base_rb = base_cs = 1.0

    def predict_cs(oriented_eta, signed_clock):
        dr = relative_acceleration(oriented_eta, base_rb)
        return fc * (base_rb - base_cs + dr / fr + signed_clock)

    bound = abs(eta) + e_eta
    rectangle = [predict_cs(x, y) for x in (-bound, bound)
                 for y in (slope - e_slope, slope + e_slope)]
    # Realistic undirected measurement can accept both standard and doubled
    # response of the hyperfine energy; the two clock species shift together.
    common_z = []
    for z in (1, 2):
        dr = fr * (z - base_rb)
        dc = fc * (z - base_cs)
        assert abs(abs(dr) - eta) <= e_eta
        assert abs(0 - slope) <= e_slope
        common_z.append({"z_Rb_and_Cs": z, "Rb_delta_r": dr, "Cs_delta_r": dc,
                         "clock_ratio_slope": 0})
    # A distinct Earth vs Sun response holds the two published rows fixed.
    unlinked_cs = fc * cfg["source_dependent_Cs_delta_z_witness"]

    test_r = complex(2e-8, -3e-8)
    def displacement(phase, r):
        return (r * cmath.exp(1j * phase)).real

    points = cfg["uniform_phase_quadrature_points"]
    sample = [displacement(2 * math.pi * j / points, test_r) for j in range(points)]
    mean_square = sum(x * x for x in sample) / points
    assert math.isclose(mean_square, abs(test_r) ** 2 / 2, rel_tol=1e-12)
    assert abs(sum(sample) / points) < 1e-22
    orthogonal = math.pi / 2 - cmath.phase(test_r)
    assert abs(displacement(orthogonal, test_r)) < 1e-22

    def half_difference(phase):
        return (displacement(phase, test_r) - displacement(phase + math.pi, test_r)) / 2
    held = (half_difference(0) + half_difference(math.pi / 2)) / math.sqrt(2)
    assert math.isclose(held, half_difference(math.pi / 4), rel_tol=1e-12)
    fitted, fit_error = clock["annual_amplitude_ratio"]
    potential = clock["annual_amplitude_U_over_c2"]
    assert abs(fitted / potential - slope) < 0.01 * e_slope
    assert abs(fit_error / potential - e_slope) < 0.01 * e_slope
    return {
        "matter": matter, "published_state_resolved_eta": [eta, e_eta],
        "Rb_hyperfine_only_one_width_sensitivity_if_bulk_1": e_eta / fr,
        "Rb_magnitude_bound_one_marginal_width_if_bulk_1": relative_acceleration(bound, 1) / fr,
        "published_off_diagonal_conditional_limit": data["phase_noise_bound_abs_r"],
        "annual_slope_from_printed_amplitude": [fitted / potential, fit_error / potential],
        "positive_U_Cs_delta_r_conditional_holdout": {
            "inputs_both_lower_ratios_1": True, "fCs_div_fRb": fc / fr,
            "two_central_orientation_options": [predict_cs(-eta, slope), predict_cs(eta, slope)],
            "one_marginal_width_either_orientation_envelope": [min(rectangle), max(rectangle)],
            "scaled_clock_one_width": fc * e_slope,
            "scaled_Rb_one_width": fc / fr * e_eta},
        "identical_zero_clock_ratio_compatible_terrestrial_fall": common_z,
        "terrestrial_Cs_delta_r_if_source_link_released": [0, unlinked_cs],
        "phase_model_check": {"illustrative_r_abs": abs(test_r),
            "uniform_single_cycle_rms": math.sqrt(mean_square),
            "phase_locked_45deg_half_difference_holdout": held}
    }


def tidy(value):
    if isinstance(value, dict):
        return {key: tidy(entry) for key, entry in value.items()}
    if isinstance(value, list):
        return [tidy(entry) for entry in value]
    return float(f"{value:.12g}") if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    result = json.dumps(tidy(calculate()), indent=2, sort_keys=True) + "\n"
    file = HERE / "results.json"
    if checking:
        if file.read_text(encoding="utf-8") != result:
            raise SystemExit("stored result differs")
    else:
        file.write_bytes(result.encode("utf-8"))
    print(hashlib.sha256(result.encode()).hexdigest()[:12])
