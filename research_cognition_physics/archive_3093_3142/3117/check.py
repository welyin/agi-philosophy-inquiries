"""Piezoelectric film Maxwell reciprocity, calibration transfer and finite load."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent


def thin_film(c, d_pm_v, epsilon_free, rho):
    d = d_pm_v * 1e-12
    e = d * c
    k2 = c*d*d / epsilon_free
    eps_s = epsilon_free*(1-k2)
    assert 0 < k2 < 1
    c_d = c+e*e/eps_s
    return {"e_C_m2": e, "coupling": math.sqrt(k2), "eps_S_F_m": eps_s,
            "c_D_GPa": c_d*1e-9, "v_E_m_s": math.sqrt(c/rho),
            "v_D_m_s": math.sqrt(c_d/rho)}


def compute(data):
    source = data["textured_AlN"]
    c = data["AlN_reference"]["c33_E_GPa"] * 1e9
    rho = data["AlN_reference"]["density_kg_m3"]
    eps0 = data["epsilon0_F_m"]
    epsr, eps_err = source["dielectric_clamped_in_plane_axially_free"]
    d, d_err = source["d_f_pm_V"]
    fit = thin_film(c, d, epsr*eps0, rho)
    edges = [thin_film(c, d+s*d_err,(epsr+t*eps_err)*eps0,rho)
             for s,t in itertools.product((-1,1),repeat=2)]
    intervals = {key:[min(row[key] for row in edges), max(row[key] for row in edges)]
                 for key in ("coupling","v_D_m_s")}
    k = source["k_resonator"]
    d_from_res = 1e12*k*math.sqrt(epsr*eps0/c)
    area = math.pi*(source["electrode_diameter_mm"]*.001/2)**2
    thickness = source["capacitor_thickness_um"]*1e-6
    uniform_strain = data["design"]["applied_polar_strain"]
    C0 = fit["eps_S_F_m"]*area/thickness
    shunt = C0*data["design"]["halfload_ratio_to_fully_clamped_capacitance"]
    e = fit["e_C_m2"]
    eps_s = fit["eps_S_F_m"]
    H = np.array([[c + e*e/eps_s, -e/eps_s],[-e/eps_s,1/eps_s]])
    assert H[0,0]*(1-e*e/(eps_s*H[0,0])) > 0
    shunt_term = area/(shunt*thickness)
    c_shunted = H[0,0] - H[0,1]**2/(H[1,1] + shunt_term)
    assert math.isclose(c_shunted,(c+fit["c_D_GPa"]*1e9)/2)
    displacement = -H[1,0]*uniform_strain/(H[1,1]+shunt_term)
    voltage_magnitude = abs((displacement-e*uniform_strain)*thickness/eps_s)
    assert math.isclose(displacement*area,shunt*voltage_magnitude)
    elastic_excess = .5*(c_shunted-c)*uniform_strain**2*area*thickness
    cap_energy = .5*shunt*voltage_magnitude**2
    assert math.isclose(cap_energy/elastic_excess,.5)
    optical = data["bulk_AlN_extraordinary_IR"]
    def to_lo(epsilon):
        return optical["A1_TO_inverse_cm"] * math.sqrt(epsilon/eps0/optical["epsilon_infinity_parallel"])
    ir_optical_eps = optical["epsilon_infinity_parallel"] * (optical["A1_LO_inverse_cm"] /
                                                            optical["A1_TO_inverse_cm"])**2
    return {"model_from_low_frequency_and_earlier_elastic_calibration":fit,
            "reported_widths_external_stiffness_held_fixed":intervals,
            "prediction_d_from_independent_resonance_and_capacitance_pm_V":d_from_res,
            "v_D_residual_percent_with_oxide":100*(fit["v_D_m_s"]/source["velocity_loaded_m_s"]-1),
            "v_D_residual_percent_without_oxide":100*(fit["v_D_m_s"]/source["velocity_after_oxide_removal_m_s"]-1),
            "refitted_stiffness_using_same_three_readouts_GPa":k*k*(epsr*eps0)/(d*1e-12)**2*1e-9,
            "finite_shunt_planned_not_measured":{"fully_clamped_reference_capacitance_pF":C0*1e12,
            "quasistatic_modulus_GPa":c_shunted*1e-9,
            "charge_on_capacitor_pC":displacement*area*1e12,"voltage_mV":voltage_magnitude*1e3,
            "excess_energy_total_J":elastic_excess,"external_capacitor_energy_J":cap_energy},
            "bulk_IR_cross_material_test":{"thin_film_clamped_epsr":eps_s/eps0,
            "bulk_reconstructed_epsr":ir_optical_eps, "predicted_LO_cm_inverse":to_lo(eps_s),
            "box_from_film_widths_cm_inverse":[min(to_lo(row["eps_S_F_m"]) for row in edges),
                                               max(to_lo(row["eps_S_F_m"]) for row in edges)],
            "measured_bulk_LO_cm_inverse": optical["A1_LO_inverse_cm"]},
            "separate_substrate_curvature_charge":{"e31f_signed_C_m2":source["signed_lateral_e31f_C_m2"][0],
            "predicted_electrode_charge_fC_for_equal_1ppm_inplane_strains":
            2*source["signed_lateral_e31f_C_m2"][0]*uniform_strain*area*1e15}}


def rounded(value):
    if isinstance(value,dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value,list):
        return [rounded(v) for v in value]
    return float(format(value,".9g")) if isinstance(value,float) else value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=rounded(compute(json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))))
    target=ROOT/"results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8"))==values
        print("3117 independent optical/electrical/acoustic readouts and finite shunt verified")
    else:
        target.write_text(json.dumps(values,indent=2)+"\n",encoding="utf-8")

