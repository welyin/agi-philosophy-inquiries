"""Finite-shell clock tests of the routed 2569 calorimeter, in units Delta and a."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def shell_kernel(radius, distance, screening):
    inner, outer = sorted((radius, distance))
    if not screening:
        return 1 / outer
    angular = math.sinh(screening * inner) / (screening * inner) if inner else 1.0
    return angular * math.exp(-screening * outer) / outer


def contrasts(values):
    return [right - 2 * mid + left for left, mid, right in zip(values, values[1:], values[2:])]


def num(value):
    return float(f"{value:.10g}") if abs(value) > 2e-13 else 0.0


def scaled_readings(radii, sources, k, ref):
    return [r * (ref - sum(m * shell_kernel(r, d, k) for d, m in sources)) for r in radii]


def thermal_test(weights, transfer):
    u, v = weights
    z = (1 + u + u*u) * (1 + v + v*v)
    rates = {-1: 0.0, 0: 0.0, 1: 0.0}

    def routed(a, b):
        rail = [0, 2, 1] if a == 1 else [a, 0, 2]
        return [rail[0] + b, rail[1] + 2, rail[2]]

    for a in range(3):
        for b in range(3):
            start = u**a * v**b / z
            flip = (a, b) in ((0, 2), (1, 1))
            for changed, prob in ((False, 1 - transfer if flip else 1), (True, transfer if flip else 0)):
                if not prob:
                    continue
                end = ((1, 1) if a == 0 else (0, 2)) if changed else (a, b)
                q = end[0] - a
                difference = [j - i for i, j in zip(routed(a, b), routed(*end))]
                assert difference == [-q, 2*q, -q]
                rates[q] += start * prob
    return rates


def calculate():
    config = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    sources = list(zip(config["source_distances"], config["source_energy_changes_per_positive_heat"]))
    radii = config["radii_in_station_spacing"]
    h = radii[1] - radii[0]
    assert all(abs(r1-r0-h) < 1e-12 for r0, r1 in zip(radii, radii[1:]))
    rates = thermal_test(config["thermal_weights"], config["transfer_probability"])
    ref = config["common_reference_offset"]
    base = scaled_readings(radii, sources, 0, ref)
    assert max(abs(x) for x in contrasts(base)) < 1e-12
    intercept = (radii[1]*base[0] - radii[0]*base[1]) / h
    assert abs(intercept - 1) < 1e-12
    assert abs((radii[-1]*base[0]-radii[0]*base[-1])/(radii[-1]-radii[0])-1) < 1e-12

    k = config["inverse_screening_length_times_station_spacing"]
    signal = scaled_readings(radii, sources, k, ref)
    v = contrasts(signal)
    t = (v[0] + v[2]) / (2*v[1])
    estimated_k = math.acosh(t) / h
    assert abs(estimated_k - k) < 1e-10
    v4_pred = 2*t*v[2] - v[1]
    last_pred = v4_pred + 2*signal[-2]-signal[-3]
    assert abs(last_pred-signal[-1]) < 1e-11
    absent_external = contrasts(scaled_readings(radii, sources[:3], k, -2.0))
    assert max(abs(b+a-2*t*m) for a,m,b in zip(absent_external,absent_external[1:],absent_external[2:])) < 1e-10

    # Interpolate the second differences to zero radius, where the regular external solution vanishes.
    center = (math.sinh(k*radii[2])*v[0]-math.sinh(k*radii[1])*v[1]) / math.sinh(k*h)
    multipole_mass = center / (2*(t-1))
    assert abs(multipole_mass-1) < 1e-10
    err=config["per_U_error"]
    v_error=4*err
    t_error=v_error*(1+abs(t))/(abs(v[1])-v_error)
    fit_bounds = [math.acosh(max(1,t-t_error))/h, math.acosh(t+t_error)/h]
    si=config["SI"]
    shift=si["G"]*si["energy_gap_J"]/(si["c"]**4*si["station_spacing_m"])
    asymmetry = (rates[1] - rates[-1])
    # Give a separate, directly checkable finite-angular average from the true 3D kernel.
    gl = __import__("numpy").polynomial.legendre.leggauss(64)
    max_error = 0.0
    for r in radii:
        for d,m in sources:
            quadr = sum(w*math.exp(-k*math.sqrt(r*r+d*d-2*r*d*x))/math.sqrt(r*r+d*d-2*r*d*x) for x,w in zip(*gl))/2
            max_error=max(max_error, abs(quadr-shell_kernel(r,d,k)))
    assert max_error < 1e-12
    return {
        "all_start_heat_probabilities_minus_zero_plus": [num(rates[i]) for i in (-1, 0, 1)],
        "clock_unit_fractional_frequency_SI": float(f"{shift:.10g}"),
        "Newton_U_for_positive_heat": list(map(num,base)), "Newton_intercept": num(intercept),
        "mean_intercept_all_starts": num(asymmetry), "screened_U": list(map(num,signal)),
        "screened_second_differences": list(map(num,v)), "calibrated_k_a": num(estimated_k),
        "k_a_conservative_bounds": list(map(num, fit_bounds)), "screened_last_U_blind":num(last_pred),
        "Newton_last_U_from_same_first_two_screened":num(signal[0]+(radii[-1]-radii[0])/h*(signal[1]-signal[0])),
        "inverse_screened_inner_monopole":num(multipole_mass), "six_axial_samples_of_H4_on_unit_sphere":0.4,
        "joint_static_simulations_not_measurements": True}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    output=json.dumps(calculate(), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    path=HERE/"results.json"
    if args.check:
        if path.read_text(encoding="utf-8") != output:
            raise SystemExit("stored results differ")
    else:
        path.write_text(output, encoding="utf-8")
    print("2574", hashlib.sha256(output.encode("utf-8")).hexdigest()[:12])
