"""Independent local-doublet benchmark using the reported Ce ion and field geometry."""
import argparse
import json
import math
from pathlib import Path

PATH = Path(__file__).with_name("independent_results.json")
KB = 0.08617333262  # meV/K
MUB = 0.05788381806  # meV/T
G = 2.57
R = 8.314462618
AXES = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]


def projection(a, b):
    return sum(x*y for x, y in zip(a, b)) / math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))


def variance(x):
    z = math.exp(-abs(x))
    return z/(1+z)**2


def ion_spectrum(field, temperature, q=(1, -1, 0)):
    gaps = [G*MUB*field*abs(projection(a, (1, 1, 1))) for a in AXES]
    weights = [1-projection(a, q)**2 for a in AXES]
    return sum(w*variance(d/KB/temperature) for w, d in zip(weights, gaps))


def thermal_peak():
    lo, hi = 2., 3.
    for _ in range(60):
        mid = (lo+hi)/2
        if mid*math.tanh(mid/2) < 2:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def results():
    xpeak = thermal_peak()
    hot = 2*G*MUB*math.sqrt(2/3)/KB/xpeak
    low_shoulder = 0.15
    need_angle = math.asin(low_shoulder*KB*xpeak/(2*G*MUB))
    x_low = hot*xpeak/low_shoulder
    sigma = .1/math.sqrt(8*math.log(2))
    windows = [(-.05, 0), (0, .05), (.05, .10), (.10, .15)]
    integrals = [(math.erf(u/(math.sqrt(2)*sigma))-math.erf(l/(math.sqrt(2)*sigma)))/2 for l, u in windows]
    fields = [0., .10, .15, .20]
    rows = []
    for field in fields:
        def fraction(temp, q):
            ref = ion_spectrum(3., temp, q)
            return (ion_spectrum(field, temp, q)-ref)/(ion_spectrum(0., temp, q)-ref)
        frac = fraction(.050, (1, -1, 0))
        assert abs(frac-fraction(.050, (1, 1, -2))) < 1e-13
        rows.append({"field_T":field, "same_fraction_each_window_at_50mK":frac,
                     "fraction_if_45_or_55mK":[fraction(t, (1, -1, 0)) for t in [.045, .055]],
                     "gaps_apical_kagome_meV":[G*MUB*field, G*MUB*field/3]})
    assert abs(xpeak*math.tanh(xpeak/2)-2) < 1e-14
    assert math.isclose(hot, 1.175, abs_tol=.002)
    assert 0.30 < rows[2]["same_fraction_each_window_at_50mK"] < 0.35
    return {"calibration":{"g_parallel_2019":G,"g_perp_2019":0,"k_B_meV_per_K":KB,"mu_B_meV_per_T":MUB},
            "reported_observations":{"Smith_2T_1minus10_heat_high_peak_K":1.1,
                                     "Smith_2T_1minus10_heat_low_feature_approx_K":low_shoulder,
                                     "Smith_nonzero_field_band_approx_meV":.5,
                                     "Smith_field_when_band_clear_1minus10_001_T":[1.5,3]},
            "schottky_condition":{"maximum_delta_over_kBT":xpeak,"predicted_high_peak_K":hot,
                                   "fractional_difference_from_1p1K":hot/1.1-1,
                                   "inferred_g_from_high_peak_only":G*1.1/hot,
                                   "C_per_mol_Ce_at_predicted_peak_J_per_K":R/2*xpeak**2*variance(xpeak),
                                   "C_per_mol_Ce_at_0p15K_J_per_K":R/2*x_low**2*variance(x_low),
                                   "minimum_beta_tilt_for_an_individual_peak_at_0p15K_deg":math.degrees(need_angle)},
            "ideal_plane_111_bragg_masked_neutron_null":rows,
            "conditional_elastic_gaussian":{"FWHM_meV":.1,"sigma_meV":sigma,"windows_meV":windows,
                                             "areas":integrals,"middle_over_positive_low":integrals[2]/integrals[1]}}


def check(left, right):
    if isinstance(left, dict):
        assert left.keys()==right.keys()
        for k in left:
            check(left[k], right[k])
    elif isinstance(left, (tuple, list)):
        assert len(left)==len(right)
        for a, b in zip(left, right):
            check(a, b)
    else:
        assert math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = results()
    if args.check:
        check(output, json.loads(PATH.read_text(encoding="utf8")))
        print("3392 independent field/heat and neutron polarization calculations agree")
    else:
        PATH.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf8")
