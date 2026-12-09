"""3439 finite-radius Hamiltonian constraint and smooth regular cores."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
SOURCE = json.loads((HERE / P["hinge_inputs"]).read_text(encoding="utf-8"))


def deficits(n, ratio):
    a = SOURCE["outer_edge_length"]
    empty = math.sqrt(8 / 3) * a
    lo, hi = empty, math.sqrt(3) * a
    for _ in range(58):
        length = (lo + hi) / 2
        if (length - empty) * length**2 < n * ratio:
            lo = length
        else:
            hi = length
    length = (lo + hi) / 2
    radius = math.sqrt(a*a - length*length / 4)
    central = 2 * math.pi - 6 * math.asin(a / (2 * radius))
    equator = 2 * (math.asin(empty / (math.sqrt(3) * a))
                   - math.asin(length / (math.sqrt(3) * a)))
    return (central, equator)


def smooth_profile(delta, order):
    # Integrate the compact departure of f' from the exterior slope.
    rc = P["core_radius"]
    r1, r2 = P["radii"]
    u, weight = np.polynomial.legendre.leggauss(order)
    u, weight = (1 + u) / 2, weight / 2
    a = -delta / (2 * math.pi)
    slope = 1 + a
    tail = np.exp(-u*u / (1-u*u))
    d_switch = 2 * u * tail / (1-u*u)**2
    shift = -a * rc * np.dot(weight, tail)
    cs = [2 * math.pi * (slope * r + shift) for r in (r1, r2)]
    area = 2 * math.pi * (slope * r2**2 / 2
                           - a * rc * np.dot(weight, (r2 - rc*u) * tail))
    integral = -4 * math.pi * a * np.dot(weight, d_switch)
    assert abs(integral - 2*delta) < 1e-10 and area < P["area_upper"]
    trace_squared = 24 * a / (math.e * rc**2)
    return {"circumferences": cs, "cone_intercept_in_f": shift, "area": area,
            "integrated_R": integral, "bound_trace_rms_for_this_area": math.sqrt(-3*delta/area),
            "sufficient_constant_K_for_dust": math.sqrt(trace_squared),
            "mean_16piG_rho_for_this_dust": integral/area + 2*trace_squared/3}


def measure(delta, error_factor):
    gap = P["radii"][1] - P["radii"][0]
    dc = (2 * math.pi-delta) * gap
    rcerr = error_factor * 2 * P["circumference_abs_error"]
    drerr = error_factor * 2 * P["radius_abs_error"]
    # The angle equals 2pi - change in circumference / proper radial thickness.
    lower = 2*math.pi - (dc + rcerr)/(gap - drerr)
    upper = 2*math.pi - (dc - rcerr)/(gap + drerr)
    return [lower, upper]


def compute():
    upstream = json.loads((HERE / P["hinge_check"]).read_text(encoding="utf-8"))
    frac = SOURCE["relative_stiffness_and_cavity_calibration_error"]
    ratio = SOURCE["cavity_energy_times_length"] / SOURCE["unloaded_longitudinal_stiffness"]
    out = []
    for n in P["occupations"]:
        nominal = deficits(n, ratio)
        smaller = deficits(n, ratio * (1-frac)/(1+frac))
        larger = deficits(n, ratio * (1+frac)/(1-frac))
        history = next(x for x in upstream["observations"] if x["n"] == n)
        for i, name in enumerate(("central", "equatorial")):
            delta = nominal[i]
            assert abs(delta - history["central_equatorial_polar_deficits"][i]) < 3e-13
            assert P["radii"][1]+P["z_length"]/2 < history["minimum_distance_to_nonincident_face_planes"]
            nominal_interval = measure(delta, 1)
            # Factor two includes adverse readings and their subsequently reported error bars.
            all_readings_upper = measure(smaller[i], 2)[1]
            assert all_readings_upper < 0
            lower = math.sqrt(-3 * all_readings_upper / P["area_upper"])
            profiles = [smooth_profile(delta, order) for order in P["quadrature_orders"]]
            assert abs(profiles[0]["area"]-profiles[1]["area"]) < 1e-13
            out.append({"n": n, "edge": name, "delta": delta, "slope": 1-delta/(2*math.pi),
                        "material_only_delta_range": [larger[i], smaller[i]],
                        "nominal_reading_delta_interval": nominal_interval,
                        "nominal_reading_Krms_floor": math.sqrt(-3*nominal_interval[1]/P["area_upper"]),
                        "all_allowed_readings_delta_upper": all_readings_upper,
                        "all_allowed_readings_Krms_floor": lower,
                        "excludes_trace_cap_even_at_worst": lower > P["hypothetical_measured_trace_rms_upper"],
                        "maximal_slice_8piG_line_energy_ceiling": all_readings_upper,
                        "explicit_smooth_fill": profiles[-1]})
    assert [x["excludes_trace_cap_even_at_worst"] for x in out] == [True, False, True, True]
    return {"edges": out}


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a, str) or isinstance(a, bool):
        return a == b
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=2e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute()
    destination = HERE / "results.json"
    if args.check:
        assert same(result, json.loads(destination.read_text(encoding="utf-8")))
        print("3439 OK: ring metrology, calibration envelope, ADM bound, positive dust fill")
    else:
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
