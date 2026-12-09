"""Charge-resolved compact square, gauge-neutral rest-mode calorimeter and winding test."""

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def fourier(qs, r, cutoff, ports):
    coeff = {0: 1.0}
    for q in qs:
        nxt = {}
        for index, weight in coeff.items():
            for m in range(-cutoff, cutoff + 1):
                dest = index + m * q
                nxt[dest] = nxt.get(dest, 0.0) + weight * r ** abs(m)
        coeff = nxt
    mass = (1 + r) / (1 - r)
    tail = len(qs) * (2 * r ** (cutoff + 1) / (1 - r)) * mass ** (len(qs)-1)
    return {str(port): coeff.get(port, 0.0) / coeff[0] for port in ports}, 2 * tail


def thermal(qs, rest, temperature, cutoff):
    # Integer multiplicities for the common, globally neutral flat rest sector.
    levels = [{} for _ in range(cutoff + 1)]
    levels[0][0] = 1
    for q in [s * q for q in qs for s in (1, -1)]:
        for n in range(1, cutoff + 1):
            for charge, count in levels[n - 1].items():
                dest = charge + q
                levels[n][dest] = levels[n].get(dest, 0) + count
    x = rest / temperature
    z = math.exp(-x)
    weights = [level.get(0, 0) * z ** n for n, level in enumerate(levels)]
    total = sum(weights)
    mean = sum(n * w for n, w in enumerate(weights)) / total
    var = sum((n-mean)**2 * w for n, w in enumerate(weights)) / total
    # For moments n^0,n^1,n^2 the unrestricted tail is bounded by the n^2 tail.
    n = cutoff + 1
    modes = 2 * len(qs)
    first = n*n * math.comb(n + modes - 1, modes-1) * z**n
    ratio = z * ((n + 1) / n)**2 * (n + modes) / (n+1)
    assert ratio < 1
    return {"rest_partition": total, "rest_energy": rest * mean, "rest_heat_capacity": x*x*var,
            "unrestricted_raw_moment_tail_bound": first/(1-ratio),
            "neutral_level_two_multiplicity": levels[2].get(0, 0),
            "neutral_level_three_multiplicity": levels[3].get(0, 0)}


def screening_count(qs, target):
    boundary, visited = {0}, {0}
    for distance in range(abs(target) + 1):
        if target in boundary:
            return distance
        neighbors = {v + sign*q for v in boundary for q in qs for sign in (-1, 1)}
        boundary = neighbors - visited
        visited |= boundary
    raise ValueError("Target not screened within this depth.")


def bath_ring(q, h, grid):
    total = second = unit = high = 0.0
    n = q*q
    for i in range(grid):
        phi = 2 * math.pi * (i / grid - 0.5)
        exponent = n * math.log1p(2*h*math.sin(phi/2)**2)
        weight = math.exp(-exponent) / (1 + 2*h*math.sin(q*phi/2)**2)
        total += weight
        second += 4*n*h*math.sin(phi/2)**2*weight
        unit += math.cos(phi)*weight
        high += math.cos(q*phi)*weight
    return {"rescaled_unit_wilson_loss": second/total,
            "unit_wilson": unit/total, "high_wilson": high/total}


def calculations(params):
    k = params["kappa"]
    a = 1 + (1-4*k*k)/(2*k**4)
    h = 1/(a-1)
    r = 1/(a + math.sqrt((a-1)*(a+1)))
    rest = math.acosh(1/(2*k)-3)
    angle = math.pi*params["angle_over_pi"]
    th = params["finite_thermal_protocol"]
    result = {"square_a": a, "single_square_curvature_h": h, "single_square_wilson": r,
              "four_dimensional_flat_rest_energy": rest, "matched_samples": {}}
    for name, qs in params["charge_sets"].items():
        sum2, sum4 = sum(q*q for q in qs), sum(q**4 for q in qs)
        corr, tail = fourier(qs, r, params["fourier_cutoff"], params["heldout_wilson_charges"])
        total_force = -sum(q*math.sin(q*angle)/(a-math.cos(q*angle)) for q in qs)
        sample = {"charge_gcd": math.gcd(*qs), "absolute_charge_budget": sum(map(abs,qs)),
                  "q2_sum": sum2, "q4_sum": sum4, "curvature": h*sum2,
                  "fourth_derivative": -(h+3*h*h)*sum4,
                  "clamped_matter_force": total_force, "free_Haar_wilson": corr,
                  "analytic_wilson_abs_error_bound": tail,
                  "min_free_quanta_for_screening": screening_count(qs, params["screening_test_charge"]),
                  "thermal_global_charge_zero": thermal(qs, rest, th["temperature"], th["total_rest_quanta_cutoff"])}
        assert abs(a*total_force-{"A":-7,"B":9}[name]) < 2e-12
        result["matched_samples"][name] = sample
    xx = rest / th["temperature"]
    result["per_sample_thermal_controls_four_species"] = {
        "unprojected_rest_heat": 8*xx**2*math.exp(-xx)/(1-math.exp(-xx))**2,
        "separately_neutral_rest_heat": 4*(2*xx)**2*math.exp(-2*xx)/(1-math.exp(-2*xx))**2}
    grow = params["growing_receiver"]
    rows = []
    for q in grow["receiver_charges"]:
        small, fine = [bath_ring(q, h, grid) for grid in grow["angular_grids"]]
        discrepancy = max(abs(fine[key]-small[key]) for key in small)
        assert discrepancy < 2e-10
        rows.append({"q": q, "N": q*q, "free_neutral_source_pair_energy_if_unit_constituents": 2*q*rest,
                     "free_neutral_pair_energy_if_primitive": 2*rest, **fine})
    c = 1/math.sqrt(h)
    # Products of the Fourier series of 1/(a-cos(cx)) and a unit normal.
    harmonics = range(-8,9)
    z = sum(r**abs(j)*math.exp(-(j*c)**2/2) for j in harmonics)
    result["growing_receiver"] = {"finite": rows, "limit": {
        "local_charge_share": 0.5, "x_second_moment_from_local_Hessian_alone": 0.5,
        "x_second_moment": sum(r**abs(j)*(1-(j*c)**2)*math.exp(-(j*c)**2/2) for j in harmonics)/z,
        "high_wilson": sum(r**abs(j)*math.exp(-((j+1)*c)**2/2) for j in harmonics)/z,
        "high_wilson_from_local_Hessian_alone": math.exp(-1/(4*h)),
        "high_local_normalized_vertex": 1/math.sqrt(2*h)}}
    return result


def normalize(value):
    if isinstance(value, float):
        return float(format(value, ".10g"))
    if isinstance(value, list):
        return [normalize(x) for x in value]
    if isinstance(value, dict):
        return {k: normalize(v) for k,v in value.items()}
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((ROOT / "inputs.json").read_text(encoding="utf8"))
    data = normalize(calculations(inputs))
    path = ROOT / "results.json"
    if args.check:
        if data != json.loads(path.read_text(encoding="utf8")):
            raise SystemExit("3396 results mismatch")
        print("3396 OK")
    else:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
