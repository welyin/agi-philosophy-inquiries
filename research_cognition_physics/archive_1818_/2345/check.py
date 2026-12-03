"""Reproduce the printed Sr clock calibration, its sensitivity and a pixel-regression identifiability test."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def rounded(x):
    return float(f"{float(x):.11g}") if abs(x)>1e-14 else 0.


def slope(x,y,weights):
    xc=x-np.average(x,weights=weights)
    yc=y-np.average(y,weights=weights)
    return np.dot(xc*weights,yc)/np.dot(xc*weights,xc)


def pixel_check(target, calibration_limit):
    # Demonstration only. No camera profile was released with the paper.
    z=np.arange(-6,7,dtype=float)/6
    weights=1+.3*np.abs(z)
    rows=[]
    for asymmetry in (0.,.5):
        count=400*np.exp(-2*z**2)+60*asymmetry*z
        y=10+target*z-.04*count
        density_fit=slope(count,y,weights)
        naive=slope(z,y-density_fit*count,weights)
        correlation_squared=slope(z,count,weights)*slope(count,z,weights)
        residual_z=z-slope(count,z,weights)*count
        residual_y=y-density_fit*count
        joint=slope(residual_z,residual_y,weights)
        np.testing.assert_allclose([naive,joint],[target*(1-correlation_squared),target],atol=1e-11)
        rows.append({"synthetic_asymmetry":asymmetry,"squared_correlation":rounded(correlation_squared),
                     "sequential_slope":rounded(naive),"joint_slope":rounded(joint)})
    return {"synthetic_examples":rows,"correlation_cap_for_bias_below_published_density_scale":
            rounded(math.sqrt(calibration_limit/abs(target)))}


def compute():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    d,b,t=cfg["density"],cfg["budget"],cfg["two_region"]
    acc,c=cfg["independent_geodetic_acceleration_m_s2"],cfg["constants"]["c_m_s"]
    geometric=acc*1e17/c**2
    ratio=d["chi12_Hz_per_count"]/d["chi8_Hz_per_count"]
    literal=abs(d["calibration_slope"]*ratio)
    without_gr=abs((d["calibration_slope"]-b["known_redshift"])*ratio)
    # Range allowed by rounding the three printed inputs to the nearest last digit.
    literal_interval=[107.5*2.425/1.395/100,108.5*2.435/1.385/100]
    assert literal_interval[0]>1.75 and literal_interval[0]<literal<literal_interval[1]
    corrected=b["weighted_pixel_gradient"]-b["dc_shift"]-b["lattice_shift"]
    assert math.isclose(corrected,b["corrected"])
    independent_variance=sum(b[k]**2 for k in ("stat","BBR","lattice_sigma","dc_sigma","pixel_sigma","zeeman_sigma"))
    def propagated(density):
        return [rounded(math.sqrt(independent_variance+density**2+other**2))
                for other in (0.,b["other_sigma_exclusive_upper"])]
    sigma_d=propagated(literal)[1]
    relative_sigma=cfg["imaging"]["sigma_um_per_pixel"]/cfg["imaging"]["um_per_pixel"]
    known_scale=abs(b["known_redshift"])
    sigma=b["corrected_sigma"]
    # Relativistic kinetic shift -<v^2>/2c^2. Classical temperature is just an equivalent scale.
    change_v2=2*abs(acc)*.001
    mass=cfg["constants"]["Sr_mass_in_u_for_scale_estimate"]*cfg["constants"]["u_kg"]
    temperature=change_v2*mass/(3*cfg["constants"]["kB_J_K"])
    return {"round":2345,"slope_unit":"1e-20 per mm","geodetic_expected_slope":rounded(geometric),
            "two_depth_calibration":{"chi_operating_over_chi8":rounded(ratio),"attenuation_factor":rounded(1/ratio),
                 "printed_input_product":rounded(literal),"range_from_printed_input_rounding":list(map(rounded,literal_interval)),
                 "paper_density_budget":d["uncertainty_printed"],"subtract_geodetic_component_first_hypothesis":rounded(without_gr),
                 "conditional_pre_density_gradient_holdout_12Erec":rounded(b["known_redshift"]+ratio*(d["calibration_slope"]-b["known_redshift"]))},
            "full_budget":{"corrected_slope":rounded(corrected),"paper_quadrature_range":propagated(d["uncertainty_printed"]),
                  "literal_quadrature_range":propagated(literal),"paper_normalized_difference_from_expected":
                  rounded((corrected-geometric)/sigma),"literal_normalized_difference_from_expected":
                  rounded((corrected-geometric)/sigma_d),"paper_sigma_from_zero":rounded(abs(corrected)/sigma),
                  "literal_sigma_from_zero":rounded(abs(corrected)/sigma_d),"approx_paper_alpha_redshift_minus_one":
                  rounded(corrected/geometric-1),"alpha_standard_uncertainty":rounded(sigma/abs(geometric))},
            "other_same_data_checks":{"two_region_normalized_difference_from_expected":
                  rounded((t["corrected_gradient"]-geometric)/t["standard_uncertainty"]),
                  "92h_fractional_noise_from_coefficient_in_1e-21":
                  rounded(t["instability_coefficient_sqrt_s"]/math.sqrt(3600*cfg["experiment"]["two_region_hours"])*1e21),
                  "pixel_scale_relative_uncertainty":rounded(relative_sigma),
                  "pixel_scale_contribution_for_abs10":rounded(relative_sigma*abs(b["weighted_pixel_gradient"]))},
            "density_position_regression":pixel_check(-known_scale,d["uncertainty_printed"]),
            "kinematic_sensitivity_for_1mm":{"required_abs_delta_mean_v_squared_m2_s2":rounded(change_v2),
                 "equivalent_3D_classical_temperature_difference_microK":rounded(temperature*1e6),
                 "ratio_to_nominal_100nK":rounded(temperature/cfg["experiment"]["cloud_temperature_approx_K"])},
            "source_record":"published aggregate and explicit calibration numbers, not raw pixels or an independent new clock test"}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(compute(),indent=2,allow_nan=False)+"\n").encode()
    out=HERE/"results.json"
    if args.check:
        if raw!=out.read_bytes():
            raise SystemExit("2345 result mismatch")
    else:
        with out.open("xb") as fp:
            fp.write(raw)
    print("2345",sha256(raw).hexdigest()[:12])
