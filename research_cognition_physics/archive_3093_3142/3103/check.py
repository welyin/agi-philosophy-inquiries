"""Jovian orbital calibration, signed light kernels, and correlated VLBI template bounds."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def run():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    dyn, radio, old, gaia = (data[n] for n in ("jovian_monopole","radio_2002","VLBI_1988","Gaia_2017"))
    jradius = dyn["radius_km"]
    apo = dyn["Io_a_km"]*(1+dyn["Io_e"])/jradius
    kepler = 4*math.pi**2 * dyn["Io_a_km"]**3 / (86400*dyn["Io_sidereal_days"])**2
    gamma, width = radio["later_reported_radial_gamma_and_sigma"]
    central, sigma = (1+gamma)/2, width/2
    lower = central - radio["band_multiplier"]*sigma
    target = math.radians(radio["closest_angle_arcmin"]/60.)
    sep = [math.radians(x) for x in radio["calibrator_separations_deg"]]
    weights = radio["calibrator_weights"]
    # Geometric worst case: the calibrator is closer to Jupiter by the target angle.
    ratios = [math.tan(target/2)/math.tan((s-target)/2) for s in sep]
    negative_budget = sum(w*r for w,r in zip(weights, ratios))
    instant_cap = 0.75 / (1-negative_budget)
    assert negative_budget < 1-0.75/lower and 0.75 < instant_cap < lower
    aa = 0.75
    chi0 = old["dof"]*old["reduced_chi2_zero"]
    chi1 = old["dof"]*old["reduced_chi2_GR"]
    # Whitened residuals are vectors with lengths sqrt(chi^2); do not assume independent epochs.
    hi = ((1-aa)*math.sqrt(chi0)+aa*math.sqrt(chi1))**2
    lo = ((1-aa)*math.sqrt(chi0)-aa*math.sqrt(chi1))**2
    nrm = [abs(math.sqrt(chi0)-math.sqrt(chi1))**2,(math.sqrt(chi0)+math.sqrt(chi1))**2]
    amplitude_range = sorted(0.5+(chi0-chi1)/(2*v) for v in nrm)
    assert amplitude_range[0] < aa < amplitude_range[1]
    # Max over rounding-to-nearest uncertainty in the one-decimal reduced chi-square values.
    hi_round = ((1-aa)*math.sqrt(chi0+0.05*old["dof"])+aa*math.sqrt(chi1+0.05*old["dof"]))**2
    return {
        "Io_apojove_RJ": apo,
        "Io_circular_estimate_GM_km3_s2": kepler,
        "Io_circular_estimate_relative_to_Juno_fitted_GM_minus_one": kepler/dyn["Juno_fitted_GM_km3_s2"]-1,
        "radio_closest_over_Io_apojove": radio["closest_impact_RJ_approx"]/apo,
        "Gaia_closest_over_Io_apojove": gaia["closest_impact_RJ"]/apo,
        "Gaia_closest_over_nominal_Juno_perijove": gaia["closest_impact_RJ"]/(1+dyn["Juno_nominal_perijove_height_km"]/jradius),
        "published_2008_constant_radial_amplitude": central,
        "published_width_in_amplitude": sigma,
        "registered_lower_band": lower,
        "long_range_common_shape_massive_fraction_upper": (1-lower)/0.25,
        "pure_constant_shape_distance_in_reported_widths": (central-0.75)/sigma,
        "single_epoch": {
            "calibrator_monopole_magnitude_over_target_bounds": ratios,
            "signed_negative_term_over_positive_bound": negative_budget,
            "arbitrary_pure_massive_positive_spectrum_transfer_cap": instant_cap,
            "fraction_upper_if_same_sensitivity_measured_only_this_epoch": (1-lower)/(1-instant_cap)
        },
        "full_fit_signed_negative_over_positive_threshold_at_lower_band": 1-0.75/lower,
        "old_1988": {
            "constant_three_quarters_chi2_possible_range_using_reported_endpoints": [lo,hi],
            "upper_allowing_reduced_chi2_rounding": hi_round,
            "best_fit_amplitude_range_from_endpoints_only": amplitude_range
        }
    }


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--write",action="store_true")
    args=parser.parse_args()
    record=run()
    file=HERE/"results.json"
    if args.write:
        file.write_text(json.dumps(record,indent=2)+"\n", encoding="utf-8")
    elif args.check:
        assert close(record,json.loads(file.read_text(encoding="utf-8")))
        print("3103: orbital coverage, radial report, signed contrast bound and 1988 covariance envelope checked")
    else:
        print(json.dumps(record,indent=2))
