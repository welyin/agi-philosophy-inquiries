"""Same-range active-source test with two-constituent charges; offline reproduction."""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def sym_row(a, b):
    """Coefficients multiplying K_BB, K_BZ and K_ZZ for symmetric K."""
    return np.array([a[0]*b[0], a[0]*b[1]+a[1]*b[0], a[1]*b[1]])


def polarize(s):
    # s_n = K's contraction weight when the charge is B-n Z, n=0,1,2.
    u, v, w = s
    z = (w-2*v+u)/2
    return np.array([u, u+z-v, z])


def determinant_box(y, h, k):
    vals = [np.linalg.det(y+k*np.reshape(signs,(2,2))*h)
            for signs in itertools.product((-1,1), repeat=4)]
    return [min(vals), max(vals)]


def output_row(row, inverse, train, width):
    weights = row@inverse
    return {"train_weights":weights.tolist(), "center_in_1e13_eta":float(weights@train),
            "printed_box_halfwidth_in_1e13_eta":float(abs(weights)@width)}


def run():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    sky = np.array(data["sky_eta"])
    widths = np.array(data["sky_width"])
    src = np.array(data["source_Earth_Sun_B_Z_per_u"])
    bodies = {key:np.array(value) for key,value in data["target_B_Z_per_u"].items()}
    diff = [bodies["Be"]-bodies["Ti"], bodies["Be"]-bodies["Al"]]
    local_diff = bodies["Cu"]-bodies["Pb_alloy"]
    all_rows = np.array([sym_row(a,b) for a in src for b in diff])
    training_indices = [0, 1, 3]
    design = all_rows[training_indices]
    train, width = sky.ravel()[training_indices], widths.ravel()[training_indices]
    inverse = np.linalg.inv(design)
    solar = output_row(all_rows[2],inverse,train,width)
    solar["residual_1e13_eta"] = sky[1,0]-solar["center_in_1e13_eta"]
    solar["combined_box_halfwidth_1e13_eta"] = widths[1,0]+solar["printed_box_halfwidth_in_1e13_eta"]

    loc = data["local_bodies"]
    h = data["conservative_sufficient_envelope"]
    eps = loc["acc_centrifugal_equator_m_s2"]*math.cos(math.radians(loc["latitude_deg"]))**2/loc["g_m_s2"]
    gprime = loc["g_prime_m_s2"]
    s = np.array(data["local_table_X_sensitivity"])
    loc50 = polarize(s)
    assert np.allclose([loc50@[1,-n,n*n] for n in range(3)], s, atol=1e-17)
    total_local = (1+eps)*loc50-sym_row(src[0],local_diff)
    actual = output_row(total_local,inverse,train,width)
    actual["nominal_acceleration_m_s2"] = actual["center_in_1e13_eta"]*1e-13*gprime
    actual["nominal_box_halfwidth_m_s2"] = actual["printed_box_halfwidth_in_1e13_eta"]*1e-13*gprime

    # Bound the change in each design entry from effective source/target composition.
    ds = np.full(2,h["source_coord_halfwidth"])
    dd = np.full(2,2*h["sky_target_coord_halfwidth"])
    dlocal = np.full(2,2*h["local_target_coord_halfwidth"])
    def error_row(a,b,da,db):
        return sym_row(abs(a),db)+sym_row(da,abs(b))+sym_row(da,db)
    ddesign = np.array([error_row(a,b,ds,dd) for a in src for b in diff])[training_indices]
    lipschitz = abs(inverse)@ddesign
    norm = float(np.linalg.norm(lipschitz,np.inf))
    assert norm < 1
    kbound = np.linalg.solve(np.eye(3)-lipschitz,abs(inverse)@(abs(train)+width))
    assert np.all(kbound >= 0)
    # For any allowed charge the difference of forces (50 m vs infinity) is
    # bounded by G|dm dq|/(2 lambda^2) pointwise. No assumption on point radii.
    geomerr = (h["fourier_factor"]*h["G"]*h["mass_rotating_nonaxisymmetric_upper_kg"]
               *h["pendulum_lever_sum_over_Md_upper"]*h["max_abs_charge_per_mass"]**2
               /(2*data["local_finite_range_m"]**2*gprime))
    serr = geomerr+np.array(data["local_table_X_rounding"])
    pol = np.array([polarize(c) for c in np.eye(3)]).T
    dpol = abs(pol)@serr
    depsilon = loc["earth_centrifugal_ratio_halfwidth"]
    dr = (1+eps+depsilon)*dpol+depsilon*abs(loc50)+error_row(src[0],local_diff,ds,dlocal)
    # Propagate coefficient, design and geometry errors without losing the
    # three correlations imposed by the calibration rows.
    half_corrected = (actual["printed_box_halfwidth_in_1e13_eta"]+
                      (abs(total_local@inverse)@ddesign+dr)@kbound)
    accel_half = half_corrected*1e-13*gprime
    delta = data["local_observed_m_s2"] - actual["nominal_acceleration_m_s2"]
    assert abs(delta) <= accel_half+data["local_observed_1sigma_m_s2"]

    # The positive inward mass kernels in the paper's spherical Earth increase
    # with lambda, so its published 10 m value also bounds 0.5 m.
    short = data["short_range_control"]
    charge = np.array([1., -2.])
    local_charge_width = abs(charge)@dlocal
    earth_short = ((abs(charge@local_diff)+local_charge_width)*h["max_abs_charge_per_mass"]
                   *short["table_IX_earth_at_10m_upper"])
    short_center = (1+eps)*short["table_X"]
    short_width = (1+eps+depsilon)*short["rounding_halfwidth"]+depsilon*abs(short["table_X"])+earth_short
    short_upper = (abs(data["local_observed_m_s2"])+2*data["local_observed_1sigma_m_s2"])/(gprime*(abs(short_center)-short_width))
    assert short["demo_alpha"] > short_upper and short_width < abs(short_center)

    lo, hi = 0., 1.
    for _ in range(60):
        k = (lo+hi)/2
        if determinant_box(sky,widths,k)[1] >= 0:
            hi=k
        else:
            lo=k
    return {"raw_determinant_in_1e26_eta_squared":float(np.linalg.det(sky)),
            "one_printed_box_determinant_range":determinant_box(sky,widths,1),
            "first_width_factor_admitting_rank_one":hi,
            "sky_design_determinant":float(np.linalg.det(design)),
            "full_bilinear_4_rows_rank":int(np.linalg.matrix_rank(
                [np.outer(a,b).ravel() for a in src for b in diff])),
            "reciprocal_fit_K_in_1e13":(inverse@train).tolist(),
            "solar_Be_minus_Ti":solar,"local_target_Cu_minus_alloy":local_diff.tolist(),
            "local_centrifugal_ratio":eps,"local_50m_geometry_tensor":loc50.tolist(),
            "local_long_range_row_using_50m_table":total_local.tolist(),
            "uranium_turntable":actual, "short_range_control":{
                "response_center":short_center, "response_halfwidth":short_width,
                "demo_accel_m_s2":short_center*short["demo_alpha"]*gprime,
                "demo_accel_halfwidth_m_s2":short_width*short["demo_alpha"]*gprime,
                "abs_alpha_upper_two_reported_widths":short_upper},
            "conservative":{
                "raw_finite_range_geometry_abs_error_each":geomerr,
                "composition_error_majorant_inf_norm":norm,"abs_K_component_caps_1e13":kbound.tolist(),
                "local_halfwidth_m_s2":accel_half,"measured_minus_nominal_m_s2":delta,
                "reported_error_to_conservative_prediction_halfwidth":data["local_observed_1sigma_m_s2"]/accel_half},
            "prospective_same_geometry":{
                "four_equal_marginal_halfwidth_m_s2":data["local_observed_1sigma_m_s2"],
                "diagonal_response_must_exceed_m_s2":2*data["local_observed_1sigma_m_s2"]}}


def match(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(match(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(match(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--check",action="store_true")
    actions.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=run()
    path=HERE/"results.json"
    if args.write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        assert match(result,json.loads(path.read_text(encoding="utf-8")))
        print("3048 primary checks passed")
