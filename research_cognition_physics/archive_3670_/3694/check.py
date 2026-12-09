"""Uniform secant and variance bounds for one redshifting anisotropic mode."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def calculate():
    cfg = read(HERE / "inputs.json")
    event = read(HERE / cfg["source_and_pole"])
    band = read(HERE / cfg["dispersion_bounds"])
    cosmo = read(HERE / cfg["background"])["flat_FLRW"]
    qlo, qhi = band["momentum_bracket_MeV"]
    wl, wh = band["stability_momentum_window_MeV"]
    bmin, bmax = band["bandwidth_MeV"]
    s = event["trial_s_MeV"]
    m = band["light_mass_MeV"]
    zmin, zmax = event["redshift_range"]
    early = cfg["early_redshift_interval"]
    late = cfg["late_redshift_interval"]
    assert wl <= qlo and qhi * (1+zmax) <= wh
    assert 0 <= early[0] < early[1] <= late[0] < late[1] <= zmin
    amin = 1-(wh+s)**2/(30*bmin**2)
    amax = 1/(1-(wh+s)**2/(48*bmin**2))

    def chord_floor(p):
        return p*(1-p*p/(24*bmin*bmin))

    mass_gap = m*m*(1/chord_floor(s) + .5/chord_floor(wl-s))
    t = s/qlo
    factor = qlo*qlo/(72*bmax*bmax)
    def lower_shape(z):
        return amin*(1+z-t)**3
    def upper_shape(z):
        return amax*(1+z+t)**3
    dz_l = late[1]-late[0]
    dz_e = early[1]-early[0]
    curvature = ((lower_shape(late[1])-upper_shape(late[0]))/dz_l
                 - (upper_shape(early[1])-lower_shape(early[0]))/dz_e)
    assert curvature > 0
    secant_gap = factor*curvature - mass_gap*(1/dz_l+1/dz_e)/qlo
    assert secant_gap > 0

    def weight(z):
        return 1/math.sqrt(cosmo["omega_m"]*(1+z)**3+cosmo["omega_lambda"])

    we = dz_e*weight(early[1])
    wlgt = dz_l*weight(late[1])
    variance_integral = secant_gap**2/(1/we+1/wlgt)
    h0 = cosmo["H0_km_s_Mpc"]/cosmo["Mpc_km"]
    time_budget = band["arrival_window_s"]*(1+1e-12)
    # A left sum bounds the conformal duration from above.
    step = zmax/512
    total_upper = step*sum(weight(i*step) for i in range(512))
    mean_square_excess = (variance_integral-2*h0*time_budget)/total_upper
    peak_speed_excess = mean_square_excess/(1+math.sqrt(1+mean_square_excess))
    assert peak_speed_excess > 0
    return {"min_late_minus_early_mean_radial_deficit":secant_gap,
            "lower_H0_integrated_vector_variance":variance_integral,
            "upper_H0_reference_distance":total_upper,
            "min_end_to_end_shortfall_if_speed_capped_lightseconds":variance_integral/(2*h0),
            "min_mean_squared_speed_excess_over_c2_if_timely":mean_square_excess,
            "min_peak_speed_excess_over_c_if_timely":peak_speed_excess}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = calculate()
    if parser.parse_args().check:
        saved = read(HERE / "results.json")
        assert saved.keys() == result.keys()
        assert all(math.isclose(x, saved[k], rel_tol=8e-12) for k,x in result.items())
        print("3694 secant gap, variance, group-speed budget and flight bound verified")
    else:
        print(json.dumps(result, indent=2))
