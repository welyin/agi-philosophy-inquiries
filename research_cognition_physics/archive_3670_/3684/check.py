"""Finite invariant-mass Dalitz ratio and a lab-frame matching counterexample."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def calculate():
    cfg = read(HERE/"inputs.json")
    matter = read(HERE/cfg["spectrum"])
    source = read(HERE/cfg["source"])
    mass = matter["reference_electron_mass_MeV"]
    pion = source["m_pi0_GeV"]*1000
    alpha = 1/source["alpha_inverse"]
    common = 2*alpha/(3*math.pi)
    x0 = (cfg["cut_MeV"]/pion)**2
    slope = source["NA62_dalitz_slope"][0]

    def rate(m, xmax=1., a=0., damping=0., nodes=64):
        # Uniform numerical integration coordinate log(q^2/M^2).
        low = math.log(max(x0,(2*m/pion)**2)) if m else math.log(x0)
        high = math.log(xmax)
        u, w = np.polynomial.legendre.leggauss(nodes)
        x = np.exp((u+1)*(high-low)/2+low)
        threshold = (2*m/pion)**2/x
        shape = (1+a*x)*np.exp(-damping*x**2)
        kernel = (1-x)**3*(1+threshold/2)*np.sqrt(1-threshold)*shape**2
        return float(common*(high-low)/2*(w@kernel))

    def primitive(x):
        return math.log(x)-3*x+1.5*x*x-x**3/3

    base = rate(mass)
    assert abs(rate(0)-common*(primitive(1.)-primitive(x0)))<1.e-15
    full = [rate(mass*r,a=slope) for r in matter["relative_masses"]]
    assert abs(full[0]-rate(mass,a=slope,nodes=48))<1.e-14
    obs, stat, syst = cfg["ktev_partial_ratio"]
    high_data = obs+cfg["statistical_comparison_halfwidths"]*math.hypot(stat,syst)
    floor = cfg["formfactor_modulus_floor"]**2*cfg["ordinary_integrated_response_floor"]
    sub = rate(mass,(cfg["auxiliary_max_MeV"]/pion)**2)
    twin = cfg["benchmark_twin_over_ordinary_response"]
    assert base*floor*(1+twin)>high_data
    # Counterexample to using the source normalization and slope alone.
    left, right = 0., 1.e5
    for _ in range(65):
        mid = (left+right)/2
        if 2*rate(mass,a=slope,damping=mid)>obs:
            left = mid
        else:
            right = mid

    case = cfg["boost_test"]
    p = case["track_MeV"]
    rec = case["reconstructed_pair_MeV"]
    pt = math.sqrt(rec**2/4-mass**2)
    px = math.sqrt(p*p-pt*pt)
    bandwidth = matter["minimum_hopping_MeV"]
    # Opposite y-components, equal x-components. Reconstruct mass using
    # exact continuum identity and stable sinc-minus-one term.
    def sinc_squared_minus_one(x):
        return -x*x/3 + 2*x**4/45 - x**6/315 + 2*x**8/14175
    shift = 4*sum(v*v*sinc_squared_minus_one(v/(2*bandwidth)) for v in (px,pt))
    direct = 4*(mass**2 + sum((2*bandwidth*math.sin(v/(2*bandwidth)))**2
                             for v in (px,pt)) - px**2)
    assert abs(direct-(rec*rec+shift))<8.e-7 and direct<0
    sufficient_B = case["conventional_pair_energy_ceiling_MeV"]**2/math.sqrt(
        6*cfg["cut_MeV"]**2*case["squared_mass_tolerance_fraction_at_cut"])
    return {
        "point_source_per_light_copy_partial_ratio": base,
        "linear_source_tree_partial_ratio_per_copy_by_mass": full,
        "all_six_unit_efficiency_linear_tree_ratio": 2*sum(full),
        "experimental_upper_comparison": high_data,
        "two_light_full_window_response_lower": base*floor*(1+twin),
        "max_relative_twin_visibility_necessary": high_data/(base*floor)-1,
        "max_combined_per_copy_response_if_equal": high_data/(2*base),
        "point_subwindow_per_light": sub,
        "two_light_subwindow_lower_if_subwindow_transfer_matched":sub*floor*(1+twin),
        "extra_shape_damping_fitted_to_holdout_diagnostic_only":mid,
        "boost_example": {"transverse_momentum_MeV":pt,"axial_momentum_MeV":px,
            "reconstructed_m2_MeV2":rec**2,"true_maxwell_virtuality_MeV2":direct,
            "kinematic_sufficient_B_MeV_for_one_percent_cut_m2":sufficient_B}
    }


def compare(live,saved):
    if isinstance(live,dict):
        assert live.keys()==saved.keys()
        for k,v in live.items():
            compare(v,saved[k])
    else:
        np.testing.assert_allclose(live,saved,rtol=5.e-10,atol=0.)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=calculate()
    if args.check:
        compare(values,read(HERE/"results.json"))
        print("3684 finite mass gate, experimental comparison and boost check passed")
    else:
        print(json.dumps(values,indent=2,allow_nan=False))
