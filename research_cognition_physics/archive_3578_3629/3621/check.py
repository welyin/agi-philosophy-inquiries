"""Resting Coulomb transport versus the depth-normalised mechanical line shape."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def electronic(scan, rates, bias, series, planck, charge, right_drop_fraction=0.0):
    left, right = rates
    width = planck * (left + right) / 2
    # I[amp] R[kohm] -> bias[mV]. The gate energy stays on the laboratory scale.
    drop = charge * 2 * np.pi * 1e9 * left * right / (left + right) * series * 1e6
    lo, hi = np.zeros_like(scan), np.full_like(scan, bias)
    for _ in range(45):
        trial = (lo + hi) / 2
        right_mu = right_drop_fraction * (bias - trial)
        diff = (np.arctan((right_mu + trial - scan) / width)
                - np.arctan((right_mu - scan) / width)) / np.pi
        mask = trial + drop * diff < bias
        lo, hi = np.where(mask, trial, lo), np.where(mask, hi, trial)
    corrected = (lo + hi) / 2
    right_mu = right_drop_fraction * (bias - corrected)
    left_mu = right_mu + corrected
    w = left / (left + right)
    slope = (w / (1 + ((scan - left_mu) / width)**2)
             + (1-w) / (1 + ((scan - right_mu) / width)**2)) / (np.pi * width)
    return width, w, left_mu, slope, right_mu


def line_shape(scan, frequency):
    ix = int(np.argmin(frequency))
    local = np.polyfit(scan[ix-1:ix+2] - scan[ix], frequency[ix-1:ix+2], 2)
    offset = -local[1] / (2 * local[0])
    minimum = float(np.polyval(local, offset))
    half_depth = minimum / 2  # 'frequency' is signed departure from the bare line.
    hits = np.flatnonzero(np.diff((frequency < half_depth).astype(int)))
    assert len(hits) == 2
    edges = [float(scan[i] + (scan[i+1] - scan[i]) * (half_depth - frequency[i])
                   / (frequency[i+1] - frequency[i])) for i in hits]
    return {"depth_MHz": -minimum, "center_meV": float(scan[ix] + offset),
            "width_meV": edges[1] - edges[0], "edges_meV": edges}


def nonlinear(scan, electronic_data, f0, h, g, start, rule):
    width, w, contact, _, right = electronic_data
    assert np.all(right == 0)  # finite-amplitude examples share the nominal wiring
    # Integral of p(mu) at the fixed reservoir potentials of each sweep point.
    def primitive(mu, lead):
        def phi(delta):
            scaled = delta / width
            return delta * np.arctan(scaled) - width / 2 * np.log1p(scaled**2)
        return mu / 2 - (w * phi(mu - lead) + (1-w) * phi(mu)) / np.pi

    base = primitive(scan, contact)
    def potential(position, extended=False):
        mu, lead, origin = (scan[None, :], contact[None, :], base[None, :]) if extended else (scan, contact, base)
        delta = primitive(mu + h * g * position, lead) - origin
        return position**2 / 2 + 2 * delta / (f0 * h)

    energy = potential(start)
    lo, hi = np.full_like(scan, -start - 4 * g / f0 - 1), np.zeros_like(scan)
    assert np.all(potential(lo) > energy) and np.all(energy > 0)
    for _ in range(43):
        mid = (lo + hi) / 2
        outside = potential(mid) > energy
        lo, hi = np.where(outside, mid, lo), np.where(outside, hi, mid)
    left = (lo + hi) / 2
    radius = (start-left) / 2
    angles, weights = rule
    pos = (start+left) / 2 + radius * np.cos(angles)
    gap = energy - potential(pos, True)
    assert np.all(gap > 0)
    period = 2 * np.sum(weights * radius * np.sin(angles) / np.sqrt(2*gap), axis=0)
    return 1000 * f0 * (2 * np.pi / period - 1)


def scenario(data, count, order):
    s, m, d = data["static"], data["mechanical"], data["design"]
    f0, h = m["bare_MHz"] / 1000, d["h_meV_per_GHz"]
    scan = np.linspace(*d["scan_meV"], count)
    rates = [s["left_rate_GHz"], s["right_rate_GHz"]]
    base = electronic(scan, rates, s["bias_mV"], s["series_kohm"], h, d["e_C"])
    roots, weights = np.polynomial.legendre.leggauss(order)
    rule = (np.pi * (1 + roots[:, None]) / 2, np.pi * weights[:, None] / 2)
    depth = m["depth_cal_MHz"]
    def calibrated(curve):
        lo, hi = 0.35, 1.4
        assert line_shape(scan, curve(lo))["depth_MHz"] < depth < line_shape(scan, curve(hi))["depth_MHz"]
        for _ in range(25):
            mid = (lo + hi) / 2
            if line_shape(scan, curve(mid))["depth_MHz"] < depth:
                lo = mid
            else:
                hi = mid
        g = (lo + hi) / 2
        return dict(line_shape(scan, curve(g)), g_GHz=g)
    def linear(elec):
        return calibrated(lambda g: 1000 * f0 * (np.sqrt(1 - 2*h*g*g*elec[3]/f0) - 1))
    finite = {str(int(z)): calibrated(lambda g: nonlinear(scan, base, f0, h, g, z, rule))
              for z in d["released_from_zero_velocity_z_over_zpm"]}
    alt = electronic(scan, rates[::-1], s["bias_mV"], s["series_kohm"], h, d["e_C"])
    fixed = electronic(scan, rates, s["bias_mV"], 0, h, d["e_C"])
    load_referred_to_right = electronic(scan, rates, s["bias_mV"], s["series_kohm"],
                                        h, d["e_C"], right_drop_fraction=1)
    return {"linear_with_series": linear(base), "linear_ideal_voltage": linear(fixed),
            "linear_swapped_rates_with_series": linear(alt), "finite_turning_point": finite,
            "linear_voltage_drop_at_right": linear(load_referred_to_right),
            "minimum_loaded_bias_mV": float(base[2].min()),
            "same_current_swapped_max_bias_error_mV": float(np.max(np.abs(base[2] - alt[2])))}


def compute(data):
    s, m, d = data["static"], data["mechanical"], data["design"]
    out = scenario(data, d["fine_grid"], d["quadrature_orders"][1])
    coarse = scenario(data, d["coarse_grid"], d["quadrature_orders"][0])
    grids = [abs(a["width_meV"]-coarse["finite_turning_point"][z]["width_meV"])
             for z,a in out["finite_turning_point"].items()]
    out["largest_width_grid_change_meV"] = max(grids)
    frac = m["depth_cal_MHz"]/m["bare_MHz"]
    c = (1-frac/4)/(2-frac)
    def bounds(width, ratio):
        return [width * math.sqrt(1/(c * (1+ratio))-1), width * math.sqrt(1/(c-ratio)-1)]
    h, arm = d["h_meV_per_GHz"], s["lever_arm_meV_per_mV"]
    left, right = s["left_rate_GHz"], s["right_rate_GHz"]
    out["fixed_nominal_any_bias_bound_meV"] = bounds(h*(left+right), left/right)
    rmax = (left+s["left_rate_half_range_GHz"])/(right-s["right_rate_half_range_GHz"])
    low, high = s["total_rate_interval_GHz"]
    amin, amax = s["lever_arm_interval_meV_per_mV"]
    out["conservative_rectangle_width_gate_mV"] = [bounds(h*low,rmax)[0]/amax, bounds(h*high,rmax)[1]/amin]
    out["measured_width_gate_mV"] = m["held_width_meV"]/arm
    out["linear_width_residual_meV"] = m["held_width_meV"] - out["linear_with_series"]["width_meV"]
    g = out["linear_with_series"]["g_GHz"]
    out["conditional_force_pN"] = d["h_J_s"] * g*1e9 / (s["zero_point_pm"]*1e-12) * 1e12
    f = np.array(m["other_peak_bare_MHz"])
    gobs = np.array(m["other_peak_fitted_g_GHz"])
    # A common force and common effective mass imply g_i sqrt(f_i) = constant.
    scale = np.sqrt(f/f[0])
    pred = gobs[0]/scale
    # min uniform allowance on each tabulated g_i (including its decimal rounding).
    spread = max((gi*si-gj*sj)/(si+sj) for gi,si in zip(gobs,scale) for gj,sj in zip(gobs,scale))
    out["cross_peak"] = {"predicted_g_from_peak1_GHz": pred.tolist(),
                         "last_fitted_minus_prediction_GHz": float(gobs[-1]-pred[-1]),
                         "min_uniform_allowance_GHz": float(spread),
                         "additional_beyond_half_last_digit_GHz": float(max(0,spread-.05))}
    assert out["fixed_nominal_any_bias_bound_meV"][1] < m["held_width_meV"]
    assert out["same_current_swapped_max_bias_error_mV"] < 1e-13 and max(grids) < .0002
    return out


def close(actual, expected):
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(close(actual[k], expected[k]) for k in actual)
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(close(a,b) for a,b in zip(actual,expected))
    return math.isclose(actual, expected, rel_tol=2e-6, abs_tol=3e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = compute(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    path = HERE/"results.json"
    if args.check:
        if not close(results, json.loads(path.read_text(encoding="utf-8"))):
            raise SystemExit("3621 mismatch")
        print("3621 OK")
    else:
        path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
