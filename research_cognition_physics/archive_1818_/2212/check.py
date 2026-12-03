"""Reconstruct spectroscopic supports and a time-of-flight difference for paired products."""
import argparse
from itertools import product
import json
from math import exp, hypot, isclose, sqrt
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent
DATA = json.loads((DIRECTORY / "inputs.json").read_bytes())


def constants():
    return [DATA["spectroscopy_cm_inverse"][s][name]
            for s in ("K2", "Rb2") for name in ("B", "D")]


def energy(label, values):
    k, r = (n * (n + 1) for n in label)
    bk, dk, br, dr = values
    return k * (bk - dk * k) + r * (br - dr * r)


def energy_window(label, vertices):
    values = [energy(label, v) for v in vertices]
    return [min(values), max(values)]


def interpolate(values):
    low, middle, high = [energy((6, n), values) for n in (7, 13, 17)]
    return (high - middle) / (high - low)


def poisson_tail(n, mean):
    term = exp(-mean)
    result = 0.
    for k in range(1, max(150, n + 100)):
        term *= mean / k
        if k >= n:
            result += term
    return result


def spectroscopy():
    values = [v for v, _ in constants()]
    vertices = list(product(*[(v - e, v + e) for v, e in constants()]))
    rows = {}
    drift = DATA["author_count_relative_drift"]
    for k, r, cycles, together, background, deviation, printed in DATA["rows"]:
        internal = energy((k, r), values)
        assert abs(internal - printed) <= .000051
        net = together - background
        rows[f"{k},{r}"] = {
            "internal_cm_inverse": internal, "net_counts": net,
            "reported_error_formula": sqrt(together + deviation**2 + (drift * net)**2),
            "detected_net_per_cycle": net / cycles,
        }
    # Below 12 cm^-1 monotonicity over the physically relevant rotational levels
    # and the first excluded k=16 and r=25 bracket the finite enumeration.
    assert min(energy((16, 1), v) for v in vertices) > 12
    assert min(energy((0, 25), v) for v in vertices) > 12
    states = [(k, r) for k in range(0, 16, 2) for r in range(1, 25, 2)]
    old, width = DATA["independent_exoergicity_cm_inverse"]
    fitted = DATA["inferred_from_threshold_population_cm_inverse"][0]
    limit = energy((12, 7), values)
    low_limit = energy_window((12, 7), vertices)[0]
    bounded = DATA["conditional_systematic_tolerance_cm_inverse"]
    weight = interpolate(values)
    others = [interpolate(v) for v in vertices]
    t0, tm, t1 = [fitted - energy((6, n), values) for n in (7, 13, 17)]
    assert isclose(tm, weight * t0 + (1 - weight) * t1)
    atomic_masses = DATA["material"]["isotope_masses_u"]
    potassium_energy_fraction = atomic_masses[1] / sum(atomic_masses)
    # Half-spacing threshold for unambiguous nearest-label classification.
    half_space = min(t0-tm, tm-t1) / 2
    return {
        "selected_tables": rows,
        "allowed_by_spectrum_and_parity_in_low_band": {
            "old_center": sum(energy(s, values) <= old for s in states),
            "old_plus_three_widths": sum(energy(s, values) <= old+3*width for s in states),
            "barrier_inferred_center": sum(energy(s, values) <= fitted for s in states)},
        "threshold_test": {
            "lower_edge_rect_one_width_spectroscopic_constants":low_limit,
            "excess_above_old_center_cm_inverse":limit-old,
            "old_printed_widths_to_edge":(limit-old)/width,
            "gap_after_old_plus_three_widths_and_extra_allowance":low_limit-old-3*width-bounded,
            "central_missing_energy_in_kelvin":(limit-old)*DATA["material"]["cm_inverse_to_kelvin"],
            "conditional_poisson_p_ge31_if_mean_at_most_11p6":poisson_tail(31, 11.6)},
        "independent_recoil_holdout": {
            "low_internal_endpoint_weight": weight, "weight_one_width_rectangle":[min(others),max(others)],
            "ratio_of_successive_gaps":(t0-tm)/(tm-t1),
            "reference_only_relative_energies_cm_inverse":[t0,tm,t1],
            "half_minimum_spacing_cm_inverse":half_space,
            "K2_fraction_of_total_in_cm_frame":potassium_energy_fraction,
            "reference_only_K2_Rb2_middle_energies":[tm*potassium_energy_fraction,
                                                     tm*(1-potassium_energy_fraction)]}}


def flight():
    optics = DATA["imaging"]
    tk, tr = optics["center_tof_us"]
    eta = optics["ion_optics_eta"]
    span = tr - tk
    weights = tk / span, tr / span
    sigma = optics["single_tof_sigma_ns"]
    m = DATA["material"]["isotope_masses_u"]
    alpha = m[0] / sum(m)
    weighted_time = alpha * tk + (1-alpha) * tr
    tmax = optics["max_birth_age_us"]

    def readings(age, pk, pr):
        return (eta * age/tk - 1)*pk, (eta * age/tr - 1)*pr

    def invert(yk, yr):
        return weights[0]*yk + weights[1]*yr

    for age, p, total in product((0., tk/eta, tr/eta, 3., tmax),
                                 (-2., 0., 3.), (-.01, 0., .01)):
        times = readings(age, p+alpha*total, -p+(1-alpha)*total)
        expected = p + (eta*age-weighted_time)/span*total
        assert isclose(invert(*times), expected, rel_tol=1e-12, abs_tol=1e-12)
    # All transverse components zero. Two physically different incoming CM momenta.
    original = readings(1, 1., -1.)
    alternate = [y / a for y, a in zip(original, readings(2, 1., 1.))]
    assert all(isclose(a,b) for a,b in zip(original, readings(2, *alternate)))
    def drift_envelope(end):
        return max(weighted_time, abs(eta*end-weighted_time))/span

    return {"axial_time_weights": weights, "uncorrelated_rms_ns": sigma*hypot(*weights),
            "rms_ns_extremes_for_unknown_correlation":[sigma*abs(weights[1]-weights[0]),
                                                        sigma*sum(weights)],
            "age_us_when_cm_leakage_vanishes":weighted_time/eta,
            "max_cm_amplification_45us":drift_envelope(tmax),
            "max_cm_amplification_if_3us":drift_envelope(3),
            "counterexample": {"observed_dimensionless_times":original,
                               "age_1us_momenta":[1, -1], "age_2us_momenta":alternate,
                               "age_2us_true_relative":alternate[0]-alpha*sum(alternate)}}


def rounded(value):
    if isinstance(value, float):
        return float(format(value, ".11g"))
    if isinstance(value, (tuple, list)):
        return [rounded(v) for v in value]
    if isinstance(value, dict):
        return {k:rounded(v) for k,v in value.items()}
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = rounded({"spectrum_and_counts":spectroscopy(), "axial_pair":flight()})
    if parser.parse_args().check:
        assert result == json.loads((DIRECTORY / "results.json").read_bytes())
        print("2212 verified paired flight times, independent spectral threshold and held-out channel.")
    else:
        print(json.dumps(result, indent=2, sort_keys=True))
