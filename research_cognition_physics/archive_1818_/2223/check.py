"""Close the BIPM force/atom-count loop without using a consensus kilogram."""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"), parse_float=F)
PPB = 10**9
MG_PER_KG = 10**6


def campaign(year):
    data = D[year]
    k, uk = data["BIPM_table_mean_and_u"]
    x, ux = data["NMIJ_table_mean_and_u"]
    center, width = 1000*(k-x), 1000*(uk+ux)
    ratios = {}
    for name, (participant, hub, printed) in data["travellers"].items():
        assert abs(participant-hub-printed) <= F(1, 10000)
        ratios[name] = (MG_PER_KG+participant)/(MG_PER_KG+hub)
    anchor = ratios["691s" if year == "2019" else "691"]
    return {
        "mean_difference_ppb_of_nominal_kg": center,
        "sum_published_widths_ppb": width,
        "one_rectangle_ppb": [center-width, center+width],
        "two_rectangle_ppb": [center-2*width, center+2*width],
        "traveller_double_ratio_minus_one_ppb":
            {name: PPB*(anchor/ratios[name]-1) for name in ("94", "E59")}
    }


def eta(kappa):
    a = 1+kappa/D["Si29_mass_u"]
    b = 1+kappa/D["Si28_mass_u"]
    return 2*(a-b)/(a+b)


def run():
    early, late = campaign("2019"), campaign("2024")
    mass = D["AVO28_mean_atomic_mass_u_for_test"]
    eps = D["proposed_kappa"]/mass
    g_to_microgal = D["nominal_gravity_for_unit_conversion_m_s2"] * 10**8
    limit = D["illustrative_total_gravity_error_microgal"]/g_to_microgal
    info = {}
    for name in ("one_rectangle_ppb", "two_rectangle_ppb"):
        lo, hi = [v/PPB for v in early[name]]
        # For a given oxide/defect-corrected sphere response, invert the exact ratio.
        pulled = [(1+eps)/(1+v)-1 for v in (hi, lo)]
        upper = (1+hi)*(1+limit)-1
        assert (1+hi)*(1+pulled[0]) == 1+eps
        assert pulled[0] > limit
        info[name] = {
            "required_falling_response_over_sphere": [u/eps for u in pulled],
            "required_FG5_minus_Rb_microgal_if_stable": [u*g_to_microgal for u in pulled],
            "conditional_positive_kappa_ceiling_at_100_microgal": mass*upper,
            "conditional_minimum_eta29_28_at_positive_kappa_ceiling": eta(mass*upper)
        }
    early_lo, early_hi = early["one_rectangle_ppb"]
    late_lo, late_hi = late["one_rectangle_ppb"]
    return {"2019":early, "2024":late,
            "2024_minus_2019_center_ppb":late["mean_difference_ppb_of_nominal_kg"]-early["mean_difference_ppb_of_nominal_kg"],
            "difference_one_rectangle_ppb":[late_lo-early_hi, late_hi-early_lo],
            "representative_clean_AVO28_anomaly":eps,
            "anomaly_relative_to_Rb_microgal_if_same_g":eps*g_to_microgal,
            "example_eta29_28":eta(D["proposed_kappa"]),
            "independent_same_lab_read":info}


def rounded(obj):
    if isinstance(obj, dict):
        return {key: rounded(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [rounded(value) for value in obj]
    return float(format(float(obj), ".12g"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = rounded(run())
    if parser.parse_args().check:
        assert result == json.loads((HERE / "results.json").read_bytes())
        print("2223 verified both comparisons, the falling-body threshold and transferred gravity holdout.")
    else:
        print(json.dumps(result, indent=2))
