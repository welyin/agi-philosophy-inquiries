"""Closure of powder vs oriented Fe stiffness, including two-site crystal geometry."""
import argparse
import json
import math
from pathlib import Path


BASE = Path(__file__).resolve().parent


def calculation(inp):
    control = inp["neutral_TPP"]
    p, dp = control["powder"]
    kx, dx = control["equatorial"]
    kz, dz = control["axial"]
    powder_model = (2*kx + kz)/3
    powder_error = math.hypot(2*dx, dz)/3
    out = {"neutral_TPP": {
        "conditional_powder_from_two_orientations": [powder_model, powder_error],
        "conditional_axial_from_powder_and_equatorial": [3*p-2*kx, math.hypot(3*dp, 2*dx)],
        "zscore_with_reported_independent_stat_errors":
            (powder_model - p) / math.hypot(dp, powder_error),
        "equatorial_minus_axial_N_m": [kx-kz, math.hypot(dx, dz)],
        "unmeasured_second_in_plane_from_trace_N_m": [3*p-kx-kz, math.hypot(3*dp, dx, dz)],
        "second_in_plane_minus_first_N_m": [3*p-2*kx-kz, math.hypot(3*dp, 2*dx, dz)]
    }}
    for name, obs in inp["proton_removed"].items():
        p, dp = obs["powder"]
        kx, dx = obs["equatorial"]
        phi = math.radians(obs["plane_angle_deg"])
        cos_phi = math.cos(phi)
        max_axial = (1 + cos_phi)/2
        kz_assuming_equal = 3*p - 2*kx
        # Two distinct positive tensors; both print the exact observed powder and shared in-plane stiffness.
        yz = [(kx, kz_assuming_equal), (kz_assuming_equal, kx)]
        rows = []
        for ky, kz in yz:
            assert math.isclose((kx + ky + kz)/3, p)
            plus = (1-max_axial)*ky + max_axial*kz
            minus = max_axial*ky + (1-max_axial)*kz
            assert math.isclose(plus-minus, cos_phi*(kz-ky))
            rows.append({"kx_ky_kz_N_m": [kx, ky, kz], "new_bisector_N_m": plus,
                         "new_orthogonal_in_transverse_plane_N_m": minus,
                         "signed_bisector_difference_N_m": plus-minus})
        weight = inp["design_only"]["conditional_lower_bound_domain_weight"]
        bound = (1+math.sqrt(1-4*weight*(1-weight)*math.sin(phi)**2))/2
        out[name] = {
            "other_two_stiffness_sum_N_m": [3*p-kx, math.hypot(3*dp, dx)],
            "kz_if_equatorial_axes_equal_N_m": [kz_assuming_equal, math.hypot(3*dp, 2*dx)],
            "max_axial_fraction_equal_weight": max_axial,
            "max_axial_fraction_if_weights_in_45_to_55_percent": bound,
            "angle_separation_condition_number_for_transverse_axes": 1/cos_phi,
            "relative_gap_sensitivity_for_one_degree_angle_error_linearized":
                math.tan(phi)*math.radians(inp["design_only"]["proposed_orientation_angle_error_deg"]),
            "transverse_axis_counterexample": rows,
            "holdout_bisector_prediction_separation_N_m":
                abs(rows[0]["new_bisector_N_m"]-rows[1]["new_bisector_N_m"])
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((BASE / "independent_inputs.json").read_text(encoding="utf8"))
    result = calculation(inputs)
    saved = BASE / "independent_results.json"
    if args.check:
        assert result == json.loads(saved.read_text(encoding="utf8"))
        print("3889 independent check OK")
    else:
        saved.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
