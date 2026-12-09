"""Compare independent wave and charge probes on the same triangular monolayer."""
import json
import sys
from math import asin, degrees, erfc, exp, pi, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def sites(cut):
    # A circular cutoff must contain complete hexagonal stars.
    bound = int(2*cut/sqrt(3)) + 1
    i, j = np.meshgrid(np.arange(-bound, bound+1), np.arange(-bound, bound+1))
    squared = i*i+i*j+j*j
    keep = (squared > 0) & (squared <= cut**2)
    return np.column_stack(((i+j/2)[keep], (sqrt(3)*j/2)[keep]))


def speeds(kappa, charge, d, cut=32, ka=0, angle=0.):
    coords = sites(cut)
    r = np.linalg.norm(coords, axis=1)
    unit = coords/r[:,None]
    kr = kappa*r
    over = np.exp(-kr)/r**3
    longitudinal = over*(3+3*kr+kr**2)
    isotropic = -over*(1+kr)
    projection = coords @ np.array([np.cos(angle), np.sin(angle)])
    weight = projection**2/2 if ka == 0 else 2*(np.sin(ka*projection/2)/ka)**2
    matrix = unit.T @ ((weight*longitudinal)[:,None]*unit) + np.eye(2)*np.dot(isotropic,weight)
    prefactor = 1000*sqrt(d["coulomb_constant_N_m2_per_C2"]/(
               d["particle_mass_kg"]*d["spacing_mm"]*0.001))*d["elementary_charge_C"]*charge
    return (prefactor*np.sqrt(np.linalg.eigvalsh(matrix)[::-1])).tolist()


def coulomb_shear(cut):
    alpha = 2*pi/sqrt(3)
    total = 0.
    for x,y in sites(cut):
        r = sqrt(x*x+y*y)
        z = alpha*r*r
        gamma32 = sqrt(pi)*erfc(sqrt(z))/2 + sqrt(z)*exp(-z)
        total += (z**1.5*exp(-z)/2-gamma32/4)/r
    return total/sqrt(pi)


def summary(d):
    cl, ct = d["pulse_CL_CT_mm_s"]
    w_l, w_t = d["pulse_widths_mm_s"]
    ml, mt = d["wake_CL_CT_mm_s"]
    u = d["scan_U_mm_s"]
    angle = lambda speed: degrees(asin(speed/u))
    previous = json.loads((HERE/"../3578/results.json").read_bytes())
    dynamic = json.loads((HERE/"../3580/results.json").read_bytes())
    strain = previous["predicted_curvatures"]
    ratio = sqrt(1+strain["isotropic"]/(4*strain["simple_shear"]))
    assert abs(ratio-dynamic["sound_L"]/dynamic["sound_T"]) < 2e-12
    dispersion = {}
    for fit,(kappa,charge) in d["finite_k_longitudinal_fits_kappa_absQe"].items():
        vl,vt = speeds(kappa,charge,d)
        assert np.allclose([vl,vt], speeds(kappa,charge,d,cut=26), rtol=2e-12)
        dispersion[fit] = {"CL_CT_mm_s":[vl,vt], "ratio":vl/vt, "half_angle_deg":angle(vt),
                           "predicted_minus_pulse_CL_CT_mm_s":[vl-cl,vt-ct]}
    theta = coulomb_shear(7)
    assert abs(theta-coulomb_shear(5)) < 1e-12
    kC = d["coulomb_constant_N_m2_per_C2"]
    a = d["spacing_mm"]*1e-3
    m = d["particle_mass_kg"]
    e = d["elementary_charge_C"]
    vmax_per_charge = 1000*sqrt(kC*e*e*theta/(m*a))
    resonance = d["charge_resonance_abs_e_corrected"]
    low_geo = sqrt((1-d["spatial_variation_mm"]/d["spacing_mm"])*
                   (1-d["diameter_width_um"]/d["tem_grain_diameter_um"])**3)
    kappa, charge = d["finite_k_longitudinal_fits_kappa_absQe"]["whole_band"]
    finite = []
    for deg in (0,30):
        ka = d["dimensionless_probe_ka"]
        raw = np.array(speeds(kappa,charge,d,ka=ka,angle=deg*pi/180))*ka/d["spacing_mm"]
        real = np.sqrt(raw**2-(d["epstein_drag_per_s"]/2)**2)
        finite.append({"angle_deg":deg,"bare_angular_frequency_L_T_per_s":raw.tolist(),
                       "dragged_real_angular_frequency_L_T_per_s":real.tolist()})
    return {"candidate_ratio":ratio, "pulse_ratio":cl/ct, "wake_ratio":ml/mt,
            "pulse_ratio_quoted_width_rectangle":[(cl-w_l)/(ct+w_t),(cl+w_l)/(ct-w_t)],
            "candidate_T_after_L_calibration":cl/ratio,"candidate_L_after_T_calibration":ct*ratio,
            "pulse_angle_forecast_deg":angle(ct),"angle_from_pulse_quoted_T_range_deg":[angle(ct-w_t),angle(ct+w_t)],
            "wake_slope_angle_deg":angle(mt),"finite_k_longitudinal_fit_predictions":dispersion,
            "dimensionless_shear_max_all_kappa":theta, "resonance_max_CT_mm_s":vmax_per_charge*resonance,
            "necessary_abs_charge_e_from_pulse_CT":ct/vmax_per_charge,
            "necessary_abs_charge_e_from_wake_CT":mt/vmax_per_charge,
            "low_geometry_low_pulse_CT_required_e":(ct-w_t)*low_geo/vmax_per_charge,
            "resonance_optimistic_max_CT_mm_s":vmax_per_charge*resonance/low_geo,
            "recomputed_mass_kg":(pi/6)*(d["tem_grain_diameter_um"]*1e-6)**3*d["mass_density_g_cm3"]*1000,
            "finite_ka_proposed_holdout":finite}


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x:
            compare(x[key],y[key])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for i,j in zip(x,y):
            compare(i,j)
    else:
        np.testing.assert_allclose(x,y,rtol=3e-10,atol=2e-12)


if __name__ == "__main__":
    result = summary(json.loads((HERE/"inputs.json").read_bytes()))
    target = HERE/"results.json"
    if "--check" in sys.argv:
        compare(result,json.loads(target.read_bytes()))
        print("3581 OK")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
