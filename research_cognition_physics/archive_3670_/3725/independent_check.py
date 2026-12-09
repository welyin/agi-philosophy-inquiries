"""Independent absolute event budget, visible-band remainder and shape transfer."""
import argparse
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
YEAR = 365.25*86400
KEV_TO_J = 1.602176634e-16


def count(inventory, exposure_s, decay_per_year):
    return inventory*(-math.expm1(-exposure_s*decay_per_year/YEAR))


def shape(energy, a, b, q=282.275, electron_mass=510.99895):
    p2 = energy*(energy+2*electron_mass)
    q2 = (q-energy)**2
    return q2**2+a*p2*q2+b*p2**2


def calculate():
    # Published values: original Rotenberg uncertainty, not converted to a Gaussian.
    lam = 1.3968e-11
    lam_lo,lam_hi = 1.3950e-11,1.3995e-11
    nuclei,nuclei_err,t = 3.279e20,.002e20,80418.8
    upper_band,upper_band_err = 9.742e6,.095e6
    extrapolated_total,extrapolated_err = 1.140e7,.029e7
    total = count(nuclei,t,lam)
    frac = 1-upper_band/total
    contributors = [1-vis/count(n,t,rate) for vis,n,rate in itertools.product(
        [upper_band-upper_band_err,upper_band+upper_band_err],
        [nuclei-nuclei_err,nuclei+nuclei_err],[lam_lo,lam_hi])]
    frac_lo,frac_hi = min(contributors),max(contributors)
    assert 0<frac_lo<frac<frac_hi<1
    original1,original2 = (.3607,.00620),(.3481,.00616)
    shape_test = ((shape(200,*original2)/shape(50,*original2))/
                  (shape(200,*original1)/shape(50,*original1)))
    # Separately constrain the recoil-only channel without assigning its output to the gas.
    rb = json.loads((HERE.parent/"3720"/"inputs.json").read_text(encoding="utf-8-sig"))["values"]
    q_hi = 282.275+.006
    daughter_rest_lower_keV = 86*931494.1
    recoil_upper_keV = q_hi*(q_hi+2*510.99895)/(2*daughter_rest_lower_keV)
    activity_upper = rb["N_Rb87"]*lam_hi/YEAR
    exposures=[]
    for window in rb["duration_s"]:
        mean=count(rb["N_Rb87"],window,lam_hi)
        any_decay=-math.expm1(-rb["N_Rb87"]*window*lam_hi/YEAR)
        exposures.append({"window_ms":window*1e3,"mean_events_upper":mean,
                          "at_least_one_decay_probability_upper":any_decay,
                          "expected_Q_upper_J":mean*q_hi*KEV_TO_J,
                          "recoil_only_mean_upper_J":mean*recoil_upper_keV*KEV_TO_J})
    return {"finite_crystal":{"nuclei":nuclei,"live_seconds":t,
                "daughter_calibrated_rate_Bq":nuclei*lam/YEAR,
                "daughter_calibrated_total_events":total,
                "daughter_exposure_box_total":[count(nuclei-nuclei_err,t,lam_lo),
                                               count(nuclei+nuclei_err,t,lam_hi)],
                "reported_above_10_keV_unfolded":upper_band,
                "reported_with_below_threshold_extrapolation":extrapolated_total,
                "central_difference_events":total-extrapolated_total,
                "reported_extrapolation_scale_events":extrapolated_err,
                "unassigned_fraction":frac,"fraction_rectangular_sensitivity":[frac_lo,frac_hi],
                "below_10keV_mean_energy_max_keV":10*frac,
                "below_10keV_mean_energy_max_using_box_keV":10*frac_hi,
                "equal_total_and_upper_spectrum_Beta23_vs_Beta32_mean_gap_keV":2*frac},
            "shape_transfer":{"energy_pair_keV":[50,200],
                "Belli_parameters":original1,"Kim_parameters":original2,
                "Kim_over_Belli_high_to_low_shape_double_ratio":shape_test,
                "a_gap_in_quadrature_printed_errors_only":
                    (original1[0]-original2[0])/math.hypot(.0010,.0018),
                "b_gap_in_quadrature_printed_errors_only":
                    (original1[1]-original2[1])/math.hypot(.00003,.00007)},
            "early_doped_crystal":{"reported_half_life_year":5.53e10,
                "rate_over_daughter_calibration":math.log(2)/(5.53e10*lam)},
            "gate":{"assumed_daughter_rest_energy_lower_keV":daughter_rest_lower_keV,
                "two_lepton_recoil_upper_eV":1000*recoil_upper_keV,
                "expected_max_total_Q_power_W":activity_upper*q_hi*KEV_TO_J,
                "expected_recoil_only_max_power_W":activity_upper*recoil_upper_keV*KEV_TO_J,
                "upper_rate_Bq":activity_upper,"examples":exposures}}


def compare(actual,expected):
    if isinstance(actual,dict):
        assert actual.keys()==expected.keys()
        for key in actual:
            compare(actual[key],expected[key])
    elif isinstance(actual,(list,tuple)):
        assert len(actual)==len(expected)
        for x,y in zip(actual,expected):
            compare(x,y)
    else:
        assert math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-70),(actual,expected)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--write",action="store_true")
    args=parser.parse_args()
    path=HERE/"independent_results.json"
    result=calculate()
    if args.write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("3725 independent count, below-threshold fraction, shape comparison and recoil check passed")
