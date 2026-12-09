"""Independent certificates for a lossy optical source driving the full four-node frame."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run():
    optical = read(HERE / "inputs.json")
    src = read(HERE / optical["insert"])
    heat = read(HERE.parent / "3671" / src["thermal"])
    q = read(HERE.parent / "3671" / src["frame"])
    mass = q["node_mass_kg"]
    cal, obs, spec = q["calibration"], q["holdout"], src["spectrum"]
    ratio = heat["observed_work_ratio"]
    lo, hi = cal["rectangle_rad_s"], cal["breathing_rad_s"]
    # Horizontal quadratures have compliance (lo^-2 + hi^-2)/(2m).
    k = 2 * mass / ((lo**-2 + hi**-2) * ratio)
    w = (4 * k / mass)**.5
    width = cal["shared_frequency_halfwidth_rad_s"]
    k_min = 2 * mass / (((lo-width)**-2 + (hi-width)**-2) * (ratio+heat["ratio_halfwidth"]))
    h_min = mass * ((hi-width)**2 - (lo+width)**2) / 2
    t, threshold = obs["clock_s"], obs["decision_threshold_m"]
    tmax = t + obs["clock_halfwidth_s"]
    number, gap = spec["excited_count"], spec["gap_at_zero_J"]
    f = -spec["gap_difference_high_minus_low_J"] / spec["calibration_span_m"]
    f_max = f + spec["absolute_halfwidth_difference_J"] / spec["calibration_span_m"]
    budget = optical["one_shot_net_budget_J"]
    # No additional mechanism directly drives the masses. This bound on lengths
    # uses the occupation ceiling alone and thus does not assume a photon cost.
    stretch_max = math.sqrt(2 / (mass * h_min)) * number * f_max * tmax
    photon = optical["h_J_s"] * optical["c_m_s"] / (optical["line_nm"] * 1e-9)
    gap_floor = optical["gap_lower_fraction"] * photon
    assert gap - f_max * stretch_max > gap_floor and optical["luminescence_net_recovery"] == 0
    physical_trigger = (threshold - obs["differential_ruler_halfwidth_m"]
                        - 1e-6 * src["fixture"]["unmodelled_hardware_allowance_um"])
    full_on_time_min = 2 / w * math.asin(threshold * mass * w**2 / (4*number*f))
    center = t - math.pi / (2*w)
    assert center - full_on_time_min/2 > 0 and center + full_on_time_min/2 < t
    # Check the peak-window variational bound from an independent discretized
    # allocation over time: place one full batch in the largest kernel bins.
    size = 100000
    grid = (np.arange(size) + .5) * (t/size)
    kernel = np.sin(w * (t-grid))
    bins = round(size * full_on_time_min / t)
    selected = np.partition(kernel, size-bins)[-bins:]
    response = 2 * number*f / (mass*w) * (t/size) * selected.sum()
    assert abs(response-threshold) < 1e-9
    cases = {}
    for tau_ns in (optical["representative_lifetime_s"] * 1e9,
                   optical["different_emitter_check_s"] * 1e9, 16.2):
        tau = tau_ns * 1e-9
        # Dimensionless-age integration concentrates evaluations in the populated interval.
        nodes, weights = np.polynomial.legendre.leggauss(72)
        z, weights = 24 * (1 + nodes), 24 * weights
        passive = 2 * number*f*tau / (mass*w) * np.dot(weights, np.exp(-z)*np.sin(w*(t-tau*z)))
        alpha = 1/tau
        analytic = 2*number*f/mass * (alpha*math.sin(w*t)/w - math.cos(w*t)
                                       + math.exp(-t/tau)) / (alpha**2 + w**2)
        assert math.isclose(passive, analytic, rel_tol=2e-12)
        # Arbitrary pumping, pathwise force bound followed by the integrated
        # population balance in expectation. Includes the force & frequency box.
        length_per_joule = math.sqrt(2/(mass*k_min)) * f_max * tau / gap_floor
        abs_bound = budget * length_per_joule
        cases[str(tau_ns)] = {
            "no_pump_linear_mean_D_m": float(passive),
            "any_time_no_pump_linear_envelope_m": 2*number*f*tau/(mass*w),
            "budget_exact_lengths_mean_abs_D_upper_m": abs_bound,
            "budget_measured_trigger_probability_upper": abs_bound/physical_trigger,
            "budget_nominal_linear_kernel_upper_m": 2*f*tau*budget/(mass*w*gap_floor),
            "budget_optical_energy_necessary_for_mean_D_threshold_exact_lengths_J": threshold/length_per_joule,
            "pump_full_occupancy_equivalent_time_to_nominal_mean_threshold_s": full_on_time_min,
            "pump_min_gross_energy_from_saturated_kernel_J": number*gap_floor*full_on_time_min/tau,
            "full_occupancy_optical_replacement_power_W": number*gap/tau,
        }
    return {
        "shape_inertia_kg": mass/4, "shape_stiffness_N_m": k,
        "max_strained_length_change_from_count_and_time_m": stretch_max,
        "min_net_loss_per_unrecovered_relaxation_J": gap_floor,
        "photon_energy_619nm_J": photon,
        "physical_length_for_possibly_positive_ruler_decision_m": physical_trigger,
        "cases_by_model_lifetime_ns": cases,
    }


def verify(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key, value in a.items():
            verify(value, b[key])
    else:
        assert math.isclose(a, b, rel_tol=2e-10, abs_tol=1e-34)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    values = run()
    target = HERE / "independent_results.json"
    if parser.parse_args().check:
        verify(values, read(target))
        print("3673 independent force, lifetime, pump and finite-length bounds passed")
    else:
        target.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
