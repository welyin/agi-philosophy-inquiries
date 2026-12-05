"""Offline checks on the two gamma branches, two pickups and two clocks."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def upper_mass(ground_line, ground_mass):
    return ground_line + math.hypot(ground_mass, ground_line)


def gap(ground_line, isomer_line, ground_mass):
    difference = ground_line - isomer_line
    doubled = 2 * upper_mass(ground_line, ground_mass) * difference
    return doubled / (ground_mass + math.sqrt(ground_mass**2 + doubled))


def partner_line(ground_line, level_gap, ground_mass):
    return ground_line - level_gap * (2 * ground_mass + level_gap) / (
        2 * upper_mass(ground_line, ground_mass))


def endpoints(row):
    value, width = row
    return value - width, value + width


def bounds(values):
    items = list(values)
    return [min(items), max(items)]


def values_at_corners(rows):
    return itertools.product(*(endpoints(row) for row in rows))


def spectroscopy(data):
    lines = data["photons"]
    old, new = lines["old"], lines["new"]
    rows = [old["ground"], old["isomer"], new["ground"], new["isomer"]]
    a, b, c, d = (row[0] for row in rows)
    ring = data["stored"]["preferred_410_weighted_keV"]
    mass = data["calibration"]["ground_mass_energy_keV"]
    # A common recoil scale is varied only in the dedicated sensitivity check.
    initial_gap = gap(a, b, mass)
    held = partner_line(c, initial_gap, mass)
    inertial_held = partner_line(c, ring[0], mass)
    assert abs(partner_line(a, initial_gap, mass) - b) < 1e-9
    assert abs(gap(c, held, mass) - initial_gap) < 1e-9
    assert abs(gap(c, inertial_held, mass) - ring[0]) < 1e-9

    def optical_residual(ax, bx, cx, dx):
        return dx - partner_line(cx, gap(ax, bx, mass), mass)

    return {
        "raw_line_differences_keV": [a-b, c-d],
        "recoil_corrected_gaps_keV": [initial_gap, gap(c, d, mass)],
        "held_2005_keV": d,
        "old_to_new_prediction_keV": held,
        "old_to_new_residual_keV": d-held,
        "old_to_new_residual_box_keV": bounds(optical_residual(*x) for x in values_at_corners(rows)),
        "old_to_new_prediction_recoil_mass_sensitivity_keV": bounds(
            partner_line(c, gap(a, b, m), m) for m in data["calibration"]["sensitivity_range_keV"]),
        "bare_to_new_prediction_keV": inertial_held,
        "bare_to_new_residual_keV": d-inertial_held,
        "bare_to_new_residual_box_keV": bounds(
            dx-partner_line(cx, rx, mass)
            for cx, dx, rx in values_at_corners([new["ground"], new["isomer"], ring])),
        "bare_minus_old_keV": ring[0]-initial_gap,
        "bare_over_old_minus_one": ring[0]/initial_gap-1,
        "bare_over_old_minus_one_box": bounds(
            rx/gap(ax, bx, mass)-1 for ax, bx, rx in values_at_corners(rows[:2]+[ring])),
    }


def pickups(data):
    rows = data["stored"]["delta_hz"]
    first_410, second_410, first_245, held_245 = (row[0] for row in rows)
    pred = first_245 * second_410 / first_410
    return {
        "pred_245_second_Hz": pred,
        "observed_245_second_Hz": held_245,
        "obs_minus_pred_Hz": held_245-pred,
        "obs_minus_pred_box_Hz": bounds(d-c*b/a for a, b, c, d in values_at_corners(rows)),
    }


def timing_and_outflow(data, spec):
    neutral = data["neutral_timing"]["mean_life_ns"]
    bare = data["stored"]["preferred_410_weighted_ms"]
    eff = data["prospective"]["full_pair_efficiency"]
    level = data["prospective"]["no_detection_limit"]

    def branch_fraction(tau_ns, half_ms):
        return math.log(2) * tau_ns * 1e-6 / half_ms

    b = branch_fraction(neutral[0], bare[0])
    branch_box = bounds(branch_fraction(t, h) for t, h in values_at_corners([neutral, bare]))
    def needed(probability):
        n = math.ceil(math.log(level)/math.log1p(-eff*probability))
        assert (n-1)*math.log1p(-eff*probability) > math.log(level) >= n*math.log1p(-eff*probability)
        return n

    mass = data["calibration"]["ground_mass_energy_keV"]
    q = spec["recoil_corrected_gaps_keV"][0]
    recoil = q*q/(2*(mass+q))
    # Two collinear massless products give this endpoint; at zero total
    # momentum the two antiparallel photons share q equally.
    minimum_sum = q-recoil
    assert abs(minimum_sum**2/(mass + math.hypot(mass, minimum_sum)) - recoil) < 1e-10
    return {
        "neutral_half_life_ns": math.log(2)*neutral[0],
        "neutral_half_life_sigma_ns": math.log(2)*neutral[1],
        "conditional_neutral_double_gamma_fraction": b,
        "neutral_double_gamma_fraction_box": branch_box,
        "registered_neutral_isomers_for_95pct_one_or_more": needed(b),
        "conservative_count_using_lower_box": needed(branch_box[0]),
        "double_gamma_rest_energy_sum_keV": [minimum_sum,q],
        "intrinsic_recoil_width_eV": 1000*recoil,
        "delta_mass_kg_on_common_gap": q * 1e3 * 1.602176634e-19 / 299792458**2,
    }


def rounded(value):
    if isinstance(value, float):
        return float(format(value, ".12g"))
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE/"inputs.json").read_bytes())
    spec = spectroscopy(data)
    output = rounded({"round": 2241, "spectroscopy": spec, "pickup": pickups(data),
                      "timing_and_outflow": timing_and_outflow(data, spec)})
    payload = (json.dumps(output, indent=2)+"\n").encode()
    path = HERE/"results.json"
    if args.check:
        if path.read_bytes() != payload:
            raise SystemExit("2241 result mismatch")
    else:
        path.write_bytes(payload)
    print("2241 verified", hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
