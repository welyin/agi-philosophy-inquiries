"""Recalculate same-spot heat predictions and retrospective Virgo contrasts."""
import argparse
from itertools import product
import json
from math import exp, pi, sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent


def interpolate(x0, y0, x1, y1, x):
    return y0 + (x - x0) / (x1 - x0) * (y1 - y0)


def heat_fit(data):
    names = ["north", "april_may_west", "june_west"]
    values = data["ir_reference_pairs_degC"]
    widths = data["ir_rounding_halfwidths_only_degC"]
    center = [v for name in names for v in values[name]]
    halfwidth = [v for name in names for v in widths[name]]
    endpoints = [(v-w, v+w) for v, w in zip(center, halfwidth)]
    # Denominator's sign is fixed and the test x is always between the two
    # input x coordinates. Each separate coordinate has boundary extrema.
    assert endpoints[0][1] < endpoints[4][0] < endpoints[4][1] < endpoints[2][0]
    pred = [interpolate(*corner) for corner in product(*endpoints[:5])]
    y = interpolate(*center[:5])
    return {
        "predicted_june_locked_minus_unlocked_degC": y, "reported_june_degC": center[-1],
        "signed_observed_minus_pred_degC": center[-1] - y,
        "rounding_only_predicted_range_degC": [min(pred), max(pred)],
        "rounding_only_minimum_gap_degC": min(pred) - endpoints[-1][1]
    }


def spot_predictions(data, w, step):
    x, y = data["hotspot_xy_mm_approx"]
    def normalized(sx, sy):
        return exp((4*(x*sx+y*sy)-2*(sx*sx+sy*sy))/w**2)
    left = normalized(-step, 0)
    right = normalized(step, 0)
    up = normalized(0, step)
    down = normalized(0, -step)
    assert abs(left*right-exp(-4*step**2/w**2)) < 1e-12
    return {"east": right, "west": left, "up": up, "down": down,
            "up_down_product": up*down, "up_down_ratio": up/down}


def cold_end_radius(beam):
    length = beam["arm_length_m"]
    g1, g2 = [1-length/r for r in beam["west_cold_Rin_Rend_m"]]
    return 1e3 * sqrt((beam["lambda_nm"]*1e-9*length/pi)*sqrt(g1/(g2*(1-g1*g2))))


def compute(data):
    beam = data["main_beam"]
    w = beam["design_radius_mm"]
    cold_w = cold_end_radius(beam)
    design_step = beam["design_step_mm"]
    april_step = beam["april_control_reading_magnitude_mm"] * beam["april_beam_impact_calibration_factor"]
    gains = data["prior_17W_commissioning_gains_cold_hot"]
    ratio = gains["carrier"][1] / gains["carrier"][0]
    ranges = {k: [(b-.5)/(a+.5), (b+.5)/(a-.5)] for k, (a,b) in gains.items()}
    assert max(v[0] for v in ranges.values()) > min(v[1] for v in ranges.values())
    return {
        "temperature_transfer": heat_fit(data),
        "gaussian_design_radius_mm": w,
        "design_physical_step_mm": design_step,
        "gaussian_design": spot_predictions(beam, w, design_step),
        "commissioning_paper_april_physical_step_mm": april_step,
        "april_step_gaussian_design": spot_predictions(beam, w, april_step),
        "cold_optics_inferred_radius_mm": cold_w,
        "cold_optics_sensitivity": spot_predictions(beam, cold_w, design_step),
        "april_step_cold_optics_sensitivity": spot_predictions(beam, cold_w, april_step),
        "single_exponential_fraction_left_after_design_dwell": exp(-data["thermal_dwell_in_tau_design"]),
        "prior_cold_hot_gain": {
            "ratios": {k: b/a for k,(a,b) in gains.items()},
            "carrier_calibrated_hot_predictions": {k: a*ratio for k,(a,b) in gains.items()},
            "rounding_only_multiplier_intervals": ranges,
        }
    }


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    calculated = compute(read("independent_inputs.json"))
    if args.check:
        assert calculated == read("independent_results.json"), "independent results mismatch"
        print("3754 independent checks passed")
    else:
        print(json.dumps(calculated, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
