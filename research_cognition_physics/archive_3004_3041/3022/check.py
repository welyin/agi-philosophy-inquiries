"""Finite ring Schwinger screening, inverse work data and electric mode readout."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def sinhc(x):
    return math.sinh(x)/x if x else 1.


def sinc(x):
    return math.sin(x)/x if x else 1.


def times(a, b):
    terms = [x*y for x in a for y in b]
    return [min(terms), max(terms)]


def sin_range(lo, hi):
    values = [math.sin(lo), math.sin(hi)]
    for j in range(math.ceil((lo-math.pi/2)/math.pi),
                   math.floor((hi-math.pi/2)/math.pi)+1):
        values.append((-1.)**j)
    return [min(values), max(values)]


def mean_force(m, charge_squared, length, r, b, d):
    image_factor = math.sinh(m*(length/2-r)) / math.sinh(m*length/2)
    return charge_squared * image_factor*sinhc(m*b/2)**2*sinhc(m*d/2)/2


def spectral_force(m, charge_squared, length, r, b, d, cutoff):
    # Fourier inverse of the periodic screened Poisson operator.
    terms = []
    for j in range(1, cutoff+1):
        k = 2*math.pi*j/length
        terms.append(k*math.sin(k*r)*sinc(k*b/2)**2*sinc(k*d/2)/(k*k+m*m))
    tail = 16*charge_squared*(length/(2*math.pi))**4/(3*length*b*b*d*cutoff**3)
    return 2*charge_squared*math.fsum(terms)/length, tail


def bracket(x, width):
    return [x-width, x+width]


def infer(inputs):
    """Only takes force and metrology inputs, never reads the generator."""
    ring, obs = inputs["ring"], inputs["calibration_force"]
    length = bracket(ring["length"], ring["length_halfwidth"])
    width = obs["absolute_halfwidth_each"]
    first, second = [bracket(v, width) for v in obs["two_values"]]
    z = [math.acosh(first[0]/(2*second[1])), math.acosh(first[1]/(2*second[0]))]
    mass = [6*z[0]/length[1], 6*z[1]/length[0]]
    n = inputs["mode_readout"]["mode_n"]
    omega = [math.hypot(6*z[0], 2*math.pi*n)/length[1],
             math.hypot(6*z[1], 2*math.pi*n)/length[0]]
    # sinh(az)/sinh(bz), a<b, decreases. Keep all unknown correlations.
    third_ratio = [math.sinh(1.5*t)/math.sinh(2*t) for t in reversed(z)]
    third = times(first, third_ratio)
    g = [math.sinh(2*t)/math.sinh(3*t) for t in reversed(z)]
    gain = [sinhc(3*t/ring["L_over_uniform_charge_width"])**2 *
            sinhc(3*t/ring["L_over_work_window"]) for t in z]
    cal = times(g, gain)
    q2 = [2*first[0]/cal[1], 2*first[1]/cal[0]]
    id_ratio = [q2[0]/(math.pi*mass[1]**2), q2[1]/(math.pi*mass[0]**2)]
    return {"mL_over_6": z, "invariant_mass": mass, "omega_n": omega,
            "third_mean_force": third, "probe_charge_squared": q2,
            "probe_q2_over_pi_m2": id_ratio}


def readout(m, w, h, tau, t, width):
    field = 2*h*m*m/(w*w)*math.sin(w*tau/2)*math.sin(w*(t+tau/2))*sinc(w*width/2)
    work = (h*m/w)**2*(1-math.cos(w*tau))
    return field, work


def readout_box(m, w, source, center):
    h = bracket(source["drive_h"], source["drive_h_halfwidth"])
    tau = bracket(source["pulse_duration"], source["pulse_duration_halfwidth"])
    t = bracket(center, source["elapsed_halfwidth"])
    prefactor = [2*h[0]*(m[0]/w[1])**2, 2*h[1]*(m[1]/w[0])**2]
    a = sin_range(w[0]*tau[0]/2, w[1]*tau[1]/2)
    b = sin_range(w[0]*(t[0]+tau[0]/2), w[1]*(t[1]+tau[1]/2))
    half_window = source["acquisition_width"]/2
    assert w[1]*half_window < math.pi
    average = [sinc(w[1]*half_window), sinc(w[0]*half_window)]
    lo, hi = times(times(times(prefactor, a), b), average)
    err = source["additive_output_error"]
    return [lo-err, hi+err]


def calculate(inputs):
    estimates = infer(inputs)
    ring = inputs["ring"]
    length = ring["length"]
    d = length/ring["L_over_work_window"]
    b = length/ring["L_over_uniform_charge_width"]
    gen = inputs["synthetic_generator_for_code_verification_only"]
    e2 = math.pi*gen["fermion_charge_squared_over_pi"]
    m = math.sqrt(e2*gen["flavors"]/(math.pi*gen["kinetic_Z"]))
    q2 = e2*gen["probe_charge_in_fermion_units"]**2
    fractions = inputs["probe_stations"]
    stations = fractions["train_R_over_L"] + [fractions["holdout_R_over_L"]]
    assert stations == [1/6, 1/3, 1/4]  # inverse identities at these stations
    entries = []
    for frac in stations:
        r = length*frac
        val = mean_force(m, q2, length, r, b, d)
        other, tail = spectral_force(m, q2, length, r, b, d, inputs["periodic_fourier_modes"])
        assert abs(val-other) <= tail
        entries.append({"center_distance": r, "mean_force_closed": val,
                        "work_difference": d*val, "fourier_force": other,
                        "absolute_fourier_tail_bound": tail})
    for x, y in zip(entries, inputs["calibration_force"]["two_values"]):
        assert abs(x["mean_force_closed"]-y) <= 5e-7
    draw = estimates["third_mean_force"]
    force = entries[-1]["mean_force_closed"]
    err = inputs["calibration_force"]["holdout_instrument_halfwidth"]
    assert draw[0] < force < draw[1]
    gap = force + inputs["contact_force_contrast"] - err - (draw[1]+err)
    assert gap > 0 and estimates["probe_q2_over_pi_m2"][0] > 0.5
    s = inputs["mode_readout"]
    w = math.hypot(m, 2*math.pi*s["mode_n"]/length)
    optical = []
    for t in s["elapsed_after_pulse"]:
        signal, work = readout(m, w, s["drive_h"], s["pulse_duration"], t,
                               s["acquisition_width"])
        bound = readout_box(estimates["invariant_mass"], estimates["omega_n"], s, t)
        assert bound[0] <= signal <= bound[1]
        optical.append({"elapsed_after_pulse": t, "electric_mode_shift": signal,
                        "pulse_work": work, "observable_box": bound})
    assert optical[0]["observable_box"][0] > 0 > optical[1]["observable_box"][1]
    shots = inputs["conditional_quadrature_sampling"]
    total_var = (estimates["invariant_mass"][1]**2/(2*estimates["omega_n"][0])
                 + shots["independent_added_variance_max"])
    statistical_width = s["additive_output_error"] - shots["calibrated_bias_max"]
    failure = len(optical)*total_var/(shots["independent_vacuum_preparations_per_window"]
                                      * statistical_width**2)
    assert failure < shots["two_window_failure_target"]
    return {"training_inference": estimates, "synthetic_stations": entries,
            "proposed_third_instrument_box": [draw[0]-err, draw[1]+err],
            "separation_from_extra_contact_including_both_read_errors": gap,
            "synthetic_omega_n": w, "finite_electrode_readout": optical,
            "conditional_single_shot_variance_cap": total_var,
            "conditional_two_window_chebyshev_failure_cap": failure}


def rounded(value):
    if isinstance(value, float):
        return round(value, 12)
    if isinstance(value, list):
        return [rounded(x) for x in value]
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    calc = rounded(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    target = HERE/"results.json"
    if args.write:
        target.write_text(json.dumps(calc, indent=2) + "\n", encoding="utf-8")
    elif json.loads(target.read_text(encoding="utf-8")) != calc:
        raise SystemExit("3022 stored results differ")
    else:
        print("3022 screening-force and spectrum check OK")
