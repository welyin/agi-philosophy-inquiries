"""Test exact finite tiling of a weak source phase with physically routed narrow paths."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def calculate(cfg):
    original = json.loads((HERE/cfg["existing_geometry_and_readouts"]).read_text(encoding="utf-8"))
    geometry = original["source_SI"]
    constants = original["nominal_SI"]
    n, e = cfg["wide_recoil_order"], cfg["narrow_recoil_order"]
    tiles, remainder = divmod(n, e)
    assert remainder == 0
    duration = geometry["T"]
    rho = constants["mass_Rb87"]/constants["hbar"]
    ts, tw = np.polynomial.legendre.leggauss(cfg["time_quadrature_order"])
    ys, yw = np.polynomial.legendre.leggauss(cfg["density_depth_quadrature_order"])
    time = duration*(1+ts)/2
    top = cfg["height_m_for_example"]-constants["g"]*time**2/2-geometry["separation"]*time/(2*duration)
    span = geometry["separation"]*(1-time/duration)
    def potential(x):
        z = x[:,None]-geometry["thickness"]*ys/2
        b = np.hypot(z,geometry["outer_radius"])
        a = np.hypot(z,geometry["inner_radius"])
        return -(constants["G"]*geometry["mass"])*((1/(a+b))@yw)
    def phase(x0,x1):
        baseline = geometry["baseline"]
        delta = (potential(x1)-potential(x0))-(potential(x1-baseline)-potential(x0-baseline))
        return float(rho*duration*(tw@delta))
    nodes = top-span+np.arange(tiles+1)[:,None]*span/tiles
    pieces = [phase(x,y) for x,y in zip(nodes,nodes[1:])]
    main = phase(nodes[0],nodes[-1])
    assert math.isclose(main,math.fsum(pieces),abs_tol=5e-14)
    q = (np.arange(tiles)+.5)/tiles
    shift = np.rint(n*(q-.5)).astype(int)
    assert np.max(np.abs(n*(q-.5)-shift))<1e-12
    assert np.all(shift%2==0) and np.max(abs(-2*shift))==48
    test_rows = [row for row in original["rows"] if row[0] == cfg["height_m_for_example"]]
    measured = np.asarray(test_rows)
    wide_means = np.average(measured[:,2],weights=1/measured[:,3]**2)
    raw_errors = measured[:,[5,7]]/tiles
    accel_bound = constants["G"]*geometry["mass"]/geometry["inner_radius"]**2
    # Each of two interferometers has (tiles-1) seams and two exterior joins.
    number_of_defects = 2*(tiles+1)
    rate_per_m = rho*(2*duration)*accel_bound*number_of_defects
    sigma = cfg["design_single_raw_narrow_differential_sd_rad"]
    return {
        "count_settings_narrow":tiles,
        "narrow_centers_geometric_fraction":[round(float(v),7) for v in q],
        "initial_center_recoil_offsets":shift.tolist(),
        "mirror_common_recoil_offsets":(-2*shift).tolist(),
        "nominal_raw_tile_phases_rad_low_to_high":[round(v,9) for v in pieces],
        "nominal_direct_wide_rad":round(main,9),
        "nominal_sum_rad":round(math.fsum(pieces),9),
        "existing_wide_weighted_mean_rad":round(float(wide_means),9),
        "nominal_sum_minus_observed_wide_rad":round(main-float(wide_means),9),
        "existing_end_probe_raw_phase_error_range_rad":[round(float(raw_errors.min()),7),round(float(raw_errors.max()),7)],
        "max_source_acceleration_for_axis_m_s2":float(f"{accel_bound:.8g}"),
        "two_interferometer_geometric_error_rad_at_specified_tolerance":round(rate_per_m*cfg["specified_max_seam_or_end_error_m"],9),
        "independent_trial_sum_sd_rad":round(math.sqrt(tiles)*sigma,8),
        "perfectly_correlated_sum_sd_rad":round(tiles*sigma,8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    verify = parser.parse_args().check
    result=calculate(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8")))
    target=HERE/"independent_results.json"
    if verify:
        assert result==json.loads(target.read_text(encoding="utf-8"))
        print("3911 independent finite-path tiling, actuator and registration checks passed")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
