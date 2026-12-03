"""Check the Fig. 5 source-data contrasts for two fermions in a double well."""

import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def bounds(row):
    value, below, above = row
    return max(0, value - below), min(1, value + above)


def interval_difference(later, earlier):
    low_l, high_l = bounds(later)
    low_e, high_e = bounds(earlier)
    return [low_l - high_e, high_l - low_e]


def covariance_floor(left, right):
    assert left >= 0 and right >= 0 and left + right <= 1
    return left * right - (1 - left - right) ** 2 / 4


def sample_phase_test():
    # Normalized preparation and read effect on the three n_R sectors.
    state = [1 / math.sqrt(3), 1j / math.sqrt(3), 1 / math.sqrt(3)]
    analyzer = [1 / 2, 1j / 2, 1 / math.sqrt(2)]
    terms = [a.conjugate() * s for a, s in zip(analyzer, state)]
    def prob(angle):
        return abs(sum(z * cmath.exp(1j * n * angle) for n, z in enumerate(terms))) ** 2
    four = [prob(j * math.pi / 2) for j in range(4)]
    estimated = sum((-1) ** j * p for j, p in enumerate(four)) / 8
    explicit = (terms[2] * terms[0].conjugate()).real
    assert math.isclose(estimated, explicit, abs_tol=1e-14)
    return {"four_probabilities": four, "second_harmonic_real": estimated,
            "after_full_intermediate_dephasing_at_each_angle": sum(abs(z) ** 2 for z in terms)}


def calculate(data):
    readings = {(i, o, int(t)): (v, minus, plus) for i, o, t, v, minus, plus in data["Fig5e"]}
    calibration = {int(t): y for t, y, _, _ in data["Fig5c"]}
    assert len(readings) == 48 and len(calibration) == 6
    early = max(calibration, key=calibration.get)
    late = min(calibration, key=calibration.get)
    left, right, spin = "updown_0", "0_updown", "up_down"
    low, high = (readings[left, right, t] for t in (early, late))
    low_s, high_s = (readings[spin, right, t] for t in (early, late))
    low_l, high_l = (readings[left, left, t] for t in (early, late))
    ch = interval_difference(high, low)
    sp = interval_difference(high_s, low_s)
    covariances = {}
    for t in (early, late):
        ll, rr = readings[left, left, t], readings[left, right, t]
        covariances[str(t)] = {"central_lower_bound": covariance_floor(ll[0], rr[0]),
                               "box_lower_bound": covariance_floor(bounds(ll)[0], bounds(rr)[0])}
    # Number at R is 2 for RR and 0 for LL. Attribute all unreported events adversarially.
    center = 2 * (high[0] + low_l[0] - 1)
    conservative = 2 * (bounds(high)[0] + bounds(low_l)[0] - 1)
    eta_min, eta_max = 0.45, 0.65
    threshold = bounds(low)[1] / bounds(high)[0]
    normalized = {
        "picked_source_x": [early, late],
        "calibration_extreme_populations": [calibration[early], calibration[late]],
        "charge_right_change_center": high[0] - low[0],
        "charge_right_change_box": ch, "spin_right_change_box": sp,
        "charge_minus_spin_change_box": [ch[0] - sp[1], ch[1] - sp[0]],
        "conditional_indicator_covariance": covariances,
        "conditional_mean_right_loading_change_lower_central": center,
        "conditional_mean_right_loading_change_lower_box": conservative,
        "full_launch_efficiency_ratio_required_for_positive_box_contrast": threshold,
        "hypothetical_efficiency_range_not_measured_per_setting": [eta_min, eta_max],
        "hypothetical_full_launch_lower_central": eta_min * high[0] - eta_max * low[0],
        "hypothetical_full_launch_lower_box": eta_min * bounds(high)[0] - eta_max * bounds(low)[1],
        "prospective_four_phase_example_only": sample_phase_test(),
    }
    assert early == 10 and late == 40 and conservative > .18 and ch[0] - sp[1] > .14
    assert all(r["box_lower_bound"] > .12 for r in covariances.values())
    return normalized


def verify_source(path, data):
    # Optional original-workbook audit. The regular stored-data check uses stdlib only.
    import openpyxl
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "a2029463a7486ad6681dc2fcb06ac88ccf0d78aa50bc5998a654032509952c7a"
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    times = {10, 20, 30, 40, 50, 60}
    c = [list(row[1:5]) for row in list(wb["Fig5c"].values)[1:] if row[1] in times]
    e = [list(row[1:7]) for row in list(wb["Fig5e"].values)[1:]]
    wb.close()
    assert c == data["Fig5c"] and e == data["Fig5e"]


def stable(value):
    if isinstance(value, dict):
        return {k: stable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [stable(v) for v in value]
    if isinstance(value, float):
        return round(value, 11) or 0.0
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source", type=Path, help="optionally verify the original Fig. 5 xlsx")
    args = parser.parse_args()
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8-sig"))
    if args.source:
        verify_source(args.source, data)
    text = json.dumps(stable(calculate(data)), indent=2, sort_keys=True) + "\n"
    dest = HERE / "results.json"
    if args.check:
        if text != dest.read_text(encoding="utf-8"):
            raise SystemExit("stored results differ")
    else:
        dest.write_bytes(text.encode("utf-8"))
    print(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12])


if __name__ == "__main__":
    main()
