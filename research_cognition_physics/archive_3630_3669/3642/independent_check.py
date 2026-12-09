"""Finite inversion of compliance and conditional fixed-strain ultrasound comparison."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def elasticity(cfg):
    # Ghosh et al., arXiv:2002.06130 Fig.3 caption (4 K) and Supplement Table II.
    normal=np.array([[190.8,85.0],[85.0,257.2]])*1e9
    moduli=np.array([normal[0,0],normal[1,1],normal[0,1]])
    fractions=np.array([5.35,3.79,10.74])*1e-5
    fraction_bounds=np.array([.25,.39,.72])*1e-5
    measured=moduli*fractions
    lo=moduli*(fractions-fraction_bounds)
    hi=moduli*(fractions+fraction_bounds)
    stress=cfg["stress_sources"]
    ta,tc=[stress[k]["slope_mK_GPa"]*1e-12 for k in ("a","c")]
    ea,ec=[stress[k]["width_mK_GPa"]*1e-12 for k in ("a","c")]
    t=np.array([2*ta,tc])
    vm=cfg["calorimetry"]["molar_volume_cm3"]*1e-6
    g=cfg["calorimetry"]["jump_C_over_T_mJ_mol_K2_approx"]*1e-3/vm
    h=normal@t
    beta=g*(t@h)
    projected=g*np.outer(h,h)/(1+beta)
    recovered=normal-np.linalg.inv(np.linalg.inv(normal)+g*np.outer(t,t))
    np.testing.assert_allclose(projected,recovered,rtol=1e-9)
    predicted=np.array([projected[0,0],projected[1,1],projected[0,1]])
    ratio=h[1]/h[0]
    strain_ratios=[]
    for sa,sc in itertools.product((-1,1),repeat=2):
        sample_h=normal@np.array([2*(ta+sa*ea),tc+sc*ec])
        strain_ratios.append(sample_h[1]/sample_h[0])
    elastic_ratio=[max(math.sqrt(lo[1]/hi[0]),lo[2]/hi[0],lo[1]/hi[2]),
                   min(math.sqrt(hi[1]/lo[0]),hi[2]/lo[0],hi[1]/lo[2])]
    assert elastic_ratio[0]<ratio<elastic_ratio[1]
    shape=np.array([1,ratio**2,ratio])
    calibrated_A=[max(lo/shape),min(hi/shape)]
    assert calibrated_A[0]<calibrated_A[1]
    max_h=normal@np.array([2*(ta+ea),tc+ec])
    # g/(1+g t.C.t) < g, so this lower bound is conservative.
    min_g=lo[0]*vm/max_h[0]**2
    implicit_g=measured[0]/h[0]**2
    required_g=implicit_g/(1-implicit_g*t@h)
    return dict(generalized_tensile_stress_slopes_K_per_GPa=(1e9*t).tolist(),stress_projection_K=h.tolist(),
        compliance_to_stiffness_denominator=1+beta, predicted_softenings_MPa=(predicted/1e6).tolist(),
        measured_softenings_MPa=(measured/1e6).tolist(), measured_to_predicted=(measured/predicted).tolist(),
        measured_width_MPa=(moduli*fraction_bounds/1e6).tolist(),
        stress_ratio_hz_ha=ratio,stress_ratio_range=[min(strain_ratios),max(strain_ratios)],
        three_ultrasound_anomalies_feasible_ratio=elastic_ratio,
        apparent_slope_ratio_CV_if_positive_additive_domains=math.sqrt(measured[0]*measured[1]/measured[2]**2-1),
        calibrated_on_in_plane_predicted_c33_and_cross_MPa=(measured[0]*shape[1:]/1e6).tolist(),
        allowed_shared_in_plane_MPa_at_nominal_ratio=(np.array(calibrated_A)/1e6).tolist(),
        required_molar_jump_from_in_plane_mJ=1e3*required_g*vm,
        lower_molar_jump_from_in_plane_with_widths_mJ=1e3*min_g,
        controlled_strain_compensation_z_over_d=-h[0]/h[1],
        pure_shear_limit_K_per_unit_tensor_strain=.60,
        equivalent_in_plane_area_leak_for_shear_resolution=.6/h[0])


def check(actual,saved):
    assert actual.keys()==saved.keys()
    for key in actual:
        np.testing.assert_allclose(actual[key],saved[key],rtol=2e-9,atol=1e-11)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    values=elasticity(json.loads((HERE/"inputs.json").read_bytes()))
    target=HERE/"independent_results.json"
    if arg.parse_args().check:
        check(values,json.loads(target.read_bytes()))
        print("3642 independent OK")
    else:
        target.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
