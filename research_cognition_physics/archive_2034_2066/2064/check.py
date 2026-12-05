"""Reconstruct a movable-mass phase transfer and a finite-width field-derivative witness."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent


def scaled(value):
    return float(format(float(value), ".10g"))


def phase(rx, geometry, constants, nt=80, nz=14):
    # Two halves of the nominal instantaneous-pulse trajectory are symmetric.
    t_nodes, t_weights = leggauss(nt)
    z_nodes, z_weights = leggauss(nz)
    duration = geometry["T"]
    time = duration * (1 + t_nodes) / 2
    depth = geometry["thickness"] * z_nodes / 2

    def potential(z):
        offset = z[:, None] - depth
        ri = np.hypot(geometry["inner_radius"], offset)
        ro = np.hypot(geometry["outer_radius"], offset)
        return -constants["G"] * geometry["mass"] * ((1 / (ri + ro)) @ z_weights)

    span = geometry["separation"] * (1 - time / duration)
    top = rx - constants["g"] * time**2 / 2 - geometry["separation"] * time / (2 * duration)
    ratio = geometry["width_ratio"]

    def three_channels(z):
        low = z - span
        half = span / (2 * ratio)
        return np.stack((potential(z) - potential(low),
                         ratio * (potential(z + half) - potential(z - half)),
                         ratio * (potential(low + half) - potential(low - half))))

    fields = three_channels(top) - three_channels(top - geometry["baseline"])
    return constants["mass_Rb87"] / constants["hbar"] * duration * (fields @ t_weights)


def run(data):
    geometry, constants = data["source_SI"], data["nominal_SI"]
    rows = np.array(data["rows"])
    channels = np.array([1., -.5, -.5])
    records = []
    summaries = []
    for rx in np.unique(rows[:, 0]):
        block = rows[rows[:, 0] == rx, 2:]
        values, errors = block[:, ::2], block[:, 1::2]
        precision = 1 / errors**2
        weights = precision / precision.sum(axis=0)
        means = (weights * values).sum(axis=0)
        diagonal_errors = 1 / np.sqrt(precision.sum(axis=0))
        box_radii = (weights * errors).sum(axis=0)
        nominal = phase(rx, geometry, constants)
        assert np.max(abs(nominal - phase(rx, geometry, constants, 112, 20))) < 2e-10
        summaries.append((means, diagonal_errors, box_radii, nominal))
        records.append(dict(Rx_m=scaled(rx), runs=len(block), mean_W_U_L_rad=list(map(scaled, means)),
                            diagonal_std_rad=list(map(scaled, diagonal_errors)),
                            one_marginal_per_row_radii=list(map(scaled, box_radii)),
                            nominal_geometry_W_U_L_rad=list(map(scaled, nominal)),
                            D_rad=scaled(channels @ means),
                            D_independent_error_rad=scaled(np.linalg.norm(channels * diagonal_errors)),
                            D_one_marginal_per_raw_row_radius_rad=scaled(abs(channels) @ box_radii)))
    # Specify the lowest and highest positive launch apex before fitting the sole normalization.
    a, b = summaries[-2:]
    transfer = b[3][0] / a[3][0]
    predicted = transfer * a[0][0]
    observed = b[0][0]
    constant_diff = observed - a[0][0]
    # For matched finite-width paths D is minus a positive average of differential V'''.
    r = geometry["width_ratio"]
    kernel = 1 / 12 + 1 / (24 * r**2)
    area = kernel * geometry["T"] * geometry["separation"]**3 / 2
    conversion = constants["hbar"] / (constants["mass_Rb87"] * area)
    weighted_field = []
    for mean, se, box, _ in (a, b):
        d = float(channels @ mean)
        rad = float(abs(channels) @ box)
        weighted_field.append(dict(central_per_m_s2=scaled(-d * conversion),
                                   one_raw_marginal_box_lower=scaled((-d - rad) * conversion),
                                   two_raw_marginal_box_lower=scaled((-d - 2 * rad) * conversion),
                                   strictly_positive_up_to_widths=scaled(-d / rad)))
    # Unit-width identities on polynomial potentials, including both finite narrow intervals.
    for degree in range(4):
        lo, hi = -.31, .69
        h = (hi-lo)/(2*r)
        poly = np.polynomial.Polynomial([0]*degree + [1])
        residual = poly(hi)-poly(lo)-r/2*(poly(hi+h)-poly(hi-h)+poly(lo+h)-poly(lo-h))
        assert abs(residual + (6*kernel if degree == 3 else 0)) < 1e-13
    assert 0 < transfer < 1 and abs(predicted-observed) < np.hypot(b[1][0],transfer*a[1][0])
    assert weighted_field[1]["two_raw_marginal_box_lower"] > 0
    # The same asymmetrical sector rotated about the beam retains every axial potential.
    nodes, weights = leggauss(24)
    inner, outer = geometry["inner_radius"], geometry["outer_radius"]
    radial = (inner+outer)/2 + (outer-inner)*nodes/2
    depth = geometry["thickness"]*nodes/2
    angular_span = np.deg2rad(geometry["azimuth_deg"])
    angular_mean = 2*np.sin(angular_span/2)/angular_span
    weight_r = weights*radial/(inner+outer)
    radial_field = radial[:, None]/(radial[:, None]**2+depth**2)**1.5
    transverse = constants["G"]*geometry["mass"]*angular_mean*(weight_r @ radial_field @ (weights/2))
    assert abs(sum(weight_r)-1) < 1e-12
    return {"locations":records, "positive_height_wide_phase_transfer":{
        "ratio_high_over_low":scaled(transfer), "scale_from_4cm_W":scaled(a[0][0]/a[3][0]),
        "predicted_9cm_rad":scaled(predicted), "observed_9cm_rad":scaled(observed),
        "observed_minus_transfer_rad":scaled(observed-predicted),
        "combined_error_independent_rows_rad":scaled(np.hypot(b[1][0],transfer*a[1][0])),
        "combined_one_marginal_per_raw_row_radius_rad":scaled(b[2][0]+abs(transfer)*a[2][0]),
        "observed_minus_flat_transfer_rad":scaled(constant_diff),
        "flat_transfer_required_common_raw_marginal_width":scaled(abs(constant_diff)/(b[2][0]+a[2][0])),
        "absolute_source_geometric_W_difference_rad":scaled(b[3][0]-a[3][0]),
        "measured_W_difference_rad":scaled(constant_diff),
        "measured_minus_source_difference_rad":scaled(constant_diff-(b[3][0]-a[3][0])),
        "difference_diagonal_std_rad":scaled(np.hypot(a[1][0], b[1][0])),
        "difference_one_marginal_per_raw_row_radius_rad":scaled(a[2][0]+b[2][0]),
        "zero_calibrated_at_4cm_predicted_9cm_rad":scaled(a[0][0]+b[3][0]-a[3][0]),
        "near_zero_height_holdout_for_offset_model":{
            "Rx_m":records[-3]["Rx_m"],"predicted_rad":scaled(a[0][0]+summaries[-3][3][0]-a[3][0]),
            "observed_rad":scaled(summaries[-3][0][0]),
            "required_common_raw_marginal_width":scaled(abs(summaries[-3][0][0]-a[0][0]-summaries[-3][3][0]+a[3][0])/(summaries[-3][2][0]+a[2][0]))},
        "absolute_nominal_mismatch_at_4cm_rad":scaled(a[0][0]-a[3][0]),
        "absolute_nominal_mismatch_at_9cm_rad":scaled(b[0][0]-b[3][0])},
        "finite_width_Peano":{"coefficient_per_cubed_span":scaled(kernel),
        "finite_width_fraction_above_point_endpoint":scaled(12*kernel-1),
        "effective_differential_V3_per_rad_SI":scaled(conversion),
        "positive_heights":weighted_field},
        "azimuth_half_turn_same_all_on_axis_predicted_phases":{
            "central_plane_transverse_acceleration_m_s2":scaled(transverse),
            "reversed_source_difference_m_s2":scaled(2*transverse)},
        "assumptions":"Raw-statistical rectangles and independent-statistical errors are reported separately; no joint likelihood or bound on trajectory-linked systematics is supplied."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    target = HERE / "results.json"
    if args.check:
        assert result == json.loads(target.read_text(encoding="utf-8"))
    else:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("2064", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
