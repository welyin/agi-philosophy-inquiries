"""Solar source response after conditional subtraction of a lunar external calibration."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def bounds(samples):
    items = list(samples)
    return [round(min(items), 8), round(max(items), 8)]


def compare(settings, fit, lunar):
    # alpha = (lunar + infall - wind - solar_rate + differential residual)/P - pp/P.
    rows = list(itertools.product(lunar, settings["solar_infall"], fit["wind"],
                                  fit["v"], settings["photon_flux_scale"],
                                  settings["pp_to_photon_flux"]))
    def residual(alpha):
        return bounds(v - l - i + w + (alpha + r)*p for l,i,w,v,p,r in rows)
    residuals = [residual(alpha) for alpha in (0, 1)]
    return {"net_solar_mass_change_if_common_G_and_other_shifts_zero":
                bounds(v-l for v,l in itertools.product(fit["v"],lunar)),
            "photon_response_if_differential_residual_zero":
                bounds((l+i-w-v)/p-r for l,i,w,v,p,r in rows),
            "extra_solar_minus_lunar_residual_needed_for_zero_or_unit": residuals,
            "min_abs_extra_residual_for_zero_or_unit":
                [round(max(0.,lo,-hi),8) for lo,hi in residuals]}


def calculate(s):
    centre, se = s["lunar_linear_rate_centre_and_width"]
    tables = {}
    for k in (1,3):
        lunar = [centre-k*se, centre+k*se]
        tables[f"{k}_published_lunar_width"] = {
            name:compare(s, fit, lunar) for name,fit in s["solar_fits"].items()}
    baseline = tables["1_published_lunar_width"]["EPM2019"]
    margin = baseline["min_abs_extra_residual_for_zero_or_unit"][0]
    assert margin > 0 and tables["3_published_lunar_width"]["EPM2019"][
        "min_abs_extra_residual_for_zero_or_unit"][0] == 0
    years = s["illustrative_years_since_lunar_reference"]
    a,sa = s["lunar_quadratic_joint_rate_centre_and_width"]
    b,sb = s["lunar_quadratic_joint_accel_centre_and_width_in_1e14_per_yr2"]
    corr = s["lunar_published_absolute_correlation"]
    possible_se = bounds(math.sqrt(sa*sa+(years*sb)**2+2*sign*corr*sa*years*sb)
                         for sign in (-1,1))
    dust, err = s["earth_dust_tonne_per_day_centre_and_width"]
    day_mass = s["mass_earth_moon_kg_for_scale"]*s["rate_unit_per_year"]/s["days_per_year"]
    # A 4-parameter reduced ledger gives a residual freedom despite two probes.
    p = 6.76
    def channels(alpha, drift, solar_rest, lunar_rest):
        return drift+solar_rest-alpha*p, drift+lunar_rest
    for d in (-3,0.2,1):
        x = channels(.7,.1,-1,.3)
        y = channels(.7+d,.1+d*p,-1,.3-d*p)
        assert all(math.isclose(xi,yi,abs_tol=1e-14) for xi,yi in zip(x,y))
    return {"round":2347, "constant_common_drift_boxes":tables,
            "joint_lunar_polynomial_at_specified_epoch":{
                "years_after_reference":years, "local_rate_to_first_order":round(a+b*years,8),
                "sigma_for_two_possible_covariance_signs":possible_se,
                "conditional_interval_if_both_coefficients_within_one_width":
                    bounds(av+years*bv for av,bv in itertools.product([a-sa,a+sa],[b-sb,b+sb]))},
            "earth_moon_source_scale":{
                "one_e_minus14_drift_in_kg_per_second":round(day_mass/86400,8),
                "EPM_one_width_margin_in_kg_per_second":round(margin*day_mass/86400,8),
                "earth_dust_entirely_retained_in_rate_units":bounds(
                    1000*x/day_mass for x in (dust-err,dust+err))}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    payload = (json.dumps(data,indent=2,allow_nan=False)+"\n").encode()
    path = HERE/"results.json"
    if args.check:
        if path.read_bytes()!=payload:
            raise SystemExit("2347 replay mismatch")
    else:
        with path.open("xb") as out:
            out.write(payload)
    print("2347",hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
