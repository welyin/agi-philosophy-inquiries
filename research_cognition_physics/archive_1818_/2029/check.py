"""Recoil, independent endpoint check and finite equal-velocity thermal bins."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def integrate(function, left, right, steps=512):
    width = (right - left) / steps
    weighted = (function(left + i * width) * (4 if i % 2 else 2)
                for i in range(1, steps))
    return width / 3 * (function(left) + function(right) + math.fsum(weighted))


def kinetic(mass, momentum):
    return momentum**2 / (math.hypot(mass, momentum) + mass)


def kinetics(delta, proton, electron):
    neutron = proton + delta
    electron_recoil = (delta**2 - electron**2) / (2 * neutron)
    endpoint = delta - electron - electron_recoil
    momentum = math.sqrt(endpoint * (endpoint + 2 * electron))
    threshold_recoil = (delta + electron)**2 / (2 * proton)
    threshold = delta + electron + threshold_recoil
    assert abs(kinetic(proton, momentum) - electron_recoil) < 1e-11
    assert abs(kinetic(electron, momentum) - endpoint) < 1e-12
    return {"delta": delta, "T_e_max": endpoint, "p_max": momentum,
            "T_p_max": electron_recoil, "IBD_threshold": threshold,
            "IBD_recoil": threshold_recoil,
            "threshold_minus_endpoint_minus_2me": threshold - endpoint - 2 * electron}


def from_momentum(momentum, proton, electron):
    delta = electron + kinetic(proton, momentum) + kinetic(electron, momentum)
    return kinetics(delta, proton, electron)


def partition_shape(mass, temperature, steps=512):
    def integrand(y):
        x = temperature * y**2 / mass
        return 2 * y**2 * math.exp(-y**2) * (1 + x) * math.sqrt(1 + x / 2)
    return integrate(integrand, 0, 10, steps)


def thermal(delta, proton, design):
    temp = design["T_MeV"]
    bins = design["gamma_minus_one_bins"]
    neutron = proton + delta
    mass_prefactor = (neutron / proton)**1.5
    shape = partition_shape(neutron, temp) / partition_shape(proton, temp)
    ratio0 = mass_prefactor * shape * math.exp(-delta / temp)
    assert abs(shape - partition_shape(neutron, temp, 1024) /
               partition_shape(proton, temp, 1024)) < 2e-13

    def bin_integral(mass, window):
        def density(u):
            return (1 + u) * math.sqrt(u * (2 + u)) * math.exp(-mass * u / temp)
        return integrate(density, *window)

    ratios = [bin_integral(neutron, w) / bin_integral(proton, w) for w in bins]
    contrast = math.log(ratios[0] / ratios[1])
    lower = delta * (bins[1][0] - bins[0][1]) / temp
    upper = delta * (bins[1][1] - bins[0][0]) / temp
    assert lower < contrast < upper
    return {"equilibrium_density_ratios": [
                ratio0 * math.exp(mu / temp)
                for mu in design["thermal_lepton_mu_difference_MeV"]],
            "relativistic_over_nonrelativistic_partition_ratio": shape,
            "finite_bin_log_contrast": contrast,
            "finite_bin_log_bounds": [lower, upper],
            "neutron_over_proton_T_ratio_erasing_velocity_contrast": neutron / proton,
            "matched_mass_alternative_log_contrast": 0.0,
            "optimistic_total_in_bins_for_one_SE": math.ceil(16 / contrast**2)}


def compute():
    data = json.loads((HERE / "inputs.json").read_bytes())
    masses, experiment, design = data["masses"], data["Nab_2026"], data["thermal_design"]
    p, e = masses["proton_MeV"], masses["electron_MeV"]
    central, stat, systematic = data["bmw"]["delta_total_stat_sys_MeV"]
    comparison = masses["comparison_only_delta_MeV"]
    observed_p, dp = experiment["pmax_MeV"]
    observed_t, dt = experiment["electron_kinetic_endpoint_MeV"]
    inferred = from_momentum(observed_p, p, e)
    ends = [from_momentum(observed_p + s * dp, p, e) for s in (-1, 1)]
    two_box = [central + s * 2 * (stat + systematic) for s in (-1, 1)]
    assert two_box[0] > e
    reread = [inferred["T_e_max"] - ends[0]["T_e_max"],
              ends[1]["T_e_max"] - inferred["T_e_max"]]
    ratio = thermal(comparison, p, design)["equilibrium_density_ratios"][0]
    equilibrium = ratio / (1 + ratio)
    wait = design["observation_s"]
    return {"kinematics_MeV": {name: kinetics(value, p, e) for name, value in
                               [("BMW", central), ("CODATA_comparison", comparison)]},
            "BMW_component_two_width_delta_range": two_box,
            "BMW_component_two_width_kinematic_range": [kinetics(v, p, e) for v in two_box],
            "Nab_proton_read_MeV": inferred,
            "Nab_proton_read_one_width_kinematics": ends,
            "Nab_electron_minus_proton_prediction_MeV": observed_t - inferred["T_e_max"],
            "Nab_predicted_endpoint_asymmetric_widths_MeV": reread,
            "Nab_difference_upper_rms_error_any_correlation_MeV_linearized":
                dt + observed_p / math.hypot(e, observed_p) * dp,
            "thermal_projections": {k: thermal(v, p, design) for k, v in
                                    [("BMW", central), ("CODATA_comparison", comparison),
                                     ("Nab_proton_read", inferred["delta"])]},
            "relaxation_example_from_all_protons": [
                equilibrium * (-math.expm1(-rate * wait))
                for rate in design["common_clock_rate_sums_for_counterexample_per_s"]],
            "t_seconds_to_reduce_initial_gap_to_one_percent": [
                math.log(100) / rate
                for rate in design["common_clock_rate_sums_for_counterexample_per_s"]]}


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return float(format(value, ".10g")) if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    result = rounded(compute())
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    path = HERE / "results.json"
    if checking:
        assert result == json.loads(path.read_bytes()), "frozen results differ"
    else:
        path.write_text(text, encoding="utf8")
    print("2029", hashlib.sha256(text.encode()).hexdigest()[:12])
