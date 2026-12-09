"""Finite-work phase actuator: analytic Gaussian averages for the actual selected neutral pair."""
import argparse
import cmath
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8-sig"))


def normal_moments(mean, variance, maximum):
    moments = [1., mean]
    for order in range(2, maximum + 1):
        moments.append(mean*moments[-1] + (order-1)*variance*moments[-2])
    return moments


def polynomial_shape(moments, time, terms):
    return sum(2*(-1)**j*time**(2*j)*moments[2*j]/math.factorial(2*j+2)
               for j in range(terms))


def averages(detuning, time, beta, inertia, mean_p, spread, wave_number):
    shift = (beta*mean_p + beta**2/2)/inertia
    delta = detuning + shift
    variance = (beta*spread/inertia)**2
    terms = 5
    real = normal_moments(delta, variance, 2*terms)
    # Weight exp[i k(P_initial-mean)]; its Gaussian moments have an imaginary mean shift.
    shifted = normal_moments(delta+1j*wave_number*beta*spread**2/inertia, variance, 2*terms)
    shape = polynomial_shape(real, time, terms)
    characteristic = cmath.exp(1j*wave_number*beta-(wave_number*spread)**2/2)
    signed = (characteristic*polynomial_shape(shifted, time, terms)).imag
    remainder = 2*time**(2*terms)*real[2*terms]/math.factorial(2*terms+2)
    assert shape > 0.999 and remainder < 1e-19
    return shape, signed/shape, remainder


def calculate():
    cfg = read("inputs.json")
    old = read(cfg["historical_pair"])
    data = read(cfg["historical_gate"])
    optical = read(cfg["optical_reference"])
    mass = read(cfg["higgs_model"])["higgs_mass_GeV"]
    row = next(r for r in old["rows"] if all(r[k] == cfg[k] for k in ("n","j","z")))
    tag = cfg["source_branch"]
    base = data["models"][tag]
    detuning = row["signed_mismatch_GeV"]/mass
    # One-parent squared matrix elements summed over the registered flavors and helicities.
    g2 = row[tag]["conditional_first_order"]/(8**2*row["rectangular_window_sinc_squared"])
    inputs = row["expected_mode_number"]*g2
    old_rate = base["leading_inclusive_tag_probability"]
    assert math.isclose(inputs*8**2*row["rectangular_window_sinc_squared"], old_rate, rel_tol=2e-14)
    mean, spread = cfg["momentum_mean"], cfg["momentum_std"]
    k = cfg["bounded_read_wave_number"]
    cases = []
    for inertia in cfg["inertia_over_inverse_mass"]:
        for beta in cfg["actuator_slopes"]:
            for t in cfg["clock_times_over_inverse_mass"]:
                shape, score, rem = averages(detuning, t, beta, inertia, mean, spread, k)
                probability = inputs*t*t*shape
                amp_error = base["cubic_amplitude_remainder"]*(t/8)**3
                margin = cfg["relative_amplitude_numerical_budget"]
                lower_amp = math.sqrt(probability)*(1-margin)-amp_error
                upper_amp = math.sqrt(probability)*(1+margin)+amp_error
                normalized = 2*amp_error/lower_amp
                # Finite-band rate without loading the actuator.
                x = detuning*t/2
                fixed = inputs*t*t*(math.sin(x)/x)**2
                score_error = 2*normalized + cfg["extra_conditional_read_margin"]
                assert abs(score) - score_error > 0.02
                if abs(t-8) < 1e-15:
                    ratio_error = abs(probability/fixed - 1)
                    assert (ratio_error < 1e-10) == (inertia > 1e6)
                cases.append({
                    "inertia":inertia,"beta":beta,"time":t,
                    "first_order_tag_rate":probability,
                    "true_tag_rate_range":[lower_amp**2,upper_amp**2],
                    "relative_rate_shift_from_fixed_gate":probability/fixed - 1,
                    "conditional_sine_prediction":score,
                    "conditional_sine_range":[score-score_error,score+score_error],
                    "gaussian_quadrature_remainder":rem,
                    "normalized_tag_state_half_trace_upper":normalized,
                    "vertex_shear_times_volume_per_net_pair_if_common_strain":-beta
                })
    return {
        "mass_in_GeV":mass, "bare_detuning_over_mass":detuning,
        "registered_inclusive_rate_fixed_gate":old_rate,
        "source_mean_number":old["total_mean_higgs_number"],
        "registered_optical_end":optical["optical_end"],
        "initial_actuator_rms_displacement":1/(2*spread),
        "initial_kinetic_energy_over_mass":[(mean**2+spread**2)/(2*i)
                                          for i in cfg["inertia_over_inverse_mass"]],
        "cases":cases
    }


def compare(first, second):
    if isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            compare(first[key], second[key])
    elif isinstance(first, list):
        assert len(first) == len(second)
        for a,b in zip(first, second):
            compare(a,b)
    else:
        assert math.isclose(first, second, rel_tol=3e-12, abs_tol=1e-45), (first, second)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        compare(result, read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print("2897 finite-mass actuator, Poisson-source tagged probability and independent momentum score passed")
