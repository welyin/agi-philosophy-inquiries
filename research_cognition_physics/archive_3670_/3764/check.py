"""Joint magnetic and thermal tests of the Ong et al. aluminum ring array."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def flux_period(h, e, units, diameter_nm):
    return 1e3 * h / (units*e*math.pi*(diameter_nm*1e-9)**2/4)


def phase_temperature(gamma):
    return math.sqrt((1-gamma)/(1+gamma))


def heat_jump(gamma):
    return (1-gamma)**1.5 * math.sqrt(1+gamma)


def predict_jump(t):
    return 4*t**3/(1+t*t)**2


def calculate(d):
    h,e = d["h_Js"],d["e_C"]
    outer,inner,width = d["outer_D_nm"],d["reported_inner_D_nm"],d["reported_radial_width_nm"]
    cases = {"reported_diameters": (inner,(outer-inner)/2),
             "outer_plus_radial_arm":(outer-2*width,width)}
    period = d["observed_period_mT"]
    perr = d["reported_plusminus_mT"]
    flux_geom = {}
    for label, (iden, radial_w) in cases.items():
        mean_d = (outer+iden)/2
        mass = (math.pi*(outer**2-iden**2)/4*d["thickness_nm"]*1e-27 *
                d["N"]*d["bulk_density_kg_m3"]*1e12)
        flux_geom[label] = {
            "inner_center_diameter_nm":[iden,mean_d],"arm_width_nm":radial_w,
            "period_for_mean_diam_2e_mT":flux_period(h,e,2,mean_d),
            "mass_if_bulk_Al_ng":mass}
    diam_bounds = [min(x[0] for x in cases.values())*(1-d["geometry_spread_fraction"]),
                   outer*(1+d["geometry_spread_fraction"])]
    candidates = {}
    for units in d["charge_candidates_e"]:
        limits=[flux_period(h,e,units,v) for v in reversed(diam_bounds)]
        candidates[str(units)]={"candidate_period_interval_mT":limits,
            "overlaps_reported_period":max(limits[0],period-perr)<=min(limits[1],period+perr)}
    assert [k for k,v in candidates.items() if v["overlaps_reported_period"]]==["2"]
    inferred_deff=[math.sqrt(4*h/(2*e*math.pi*x*1e-3))*1e9 for x in [period+perr,period,period-perr]]
    model={}
    for label, D,w in [("paper_literal_geometry_for_fits",(outer+inner)/2, width),
                       ("reported_diameters_radial_consistency",(outer+inner)/2,(outer-inner)/2),
                       ("reported_arm_radial_consistency", outer-width,width)]:
        rows=[]
        for f in d["flux_cycles"]:
            n = min(range(-6,7),key=lambda n:(n-f)**2+(n*n/3+f*f)*(w/D)**2)
            coeff = (2/D)**2*((n-f)**2+(n*n/3+f*f)*(w/D)**2)
            a = coeff*d["fit_phase_xi_nm"]**2
            b = coeff*d["fit_jump_xi_nm"]**2
            assert max(a,b)<1
            t = phase_temperature(a)
            c = heat_jump(a)
            cb = heat_jump(b)
            assert abs(c-predict_jump(t))<1e-14
            ut=d["held_acceptance_temperature_ratio_halfwidth"]
            uc=d["held_acceptance_jump_ratio_halfwidth"]
            # Only valid over the positive monotone branch used by the films.
            allowed = [predict_jump(t-ut)-uc,predict_jump(min(1.,t+ut))+uc]
            rows.append({"flux_cycles":f,"winding":n,"calibration_t":t,
                         "joint_prediction_c":c,"held_jump_fit_c":cb,"absolute_difference":c-cb,
                         "thermal_fit_depression_divided_by_joint_depression":(1-cb)/(1-c),
                         "predicted_observed_c_interval_for_design_error":allowed,
                         "held_fit_center_rejected_with_design_errors":not allowed[0]<=cb<=allowed[1]})
        model[label]=rows
    phase_cal = d["fit_phase_xi_nm"]
    thermal_fit = d["fit_jump_xi_nm"]
    l_s=d["mean_free_path_nm"]
    xi=d["dirty_prefactor"]*math.sqrt(d["Pippard_nm"]*l_s)
    return {"geometry_cases":flux_geom,"conservative_design_diameter_envelope_nm":diam_bounds,
            "charge_candidates_assuming_unit_period":candidates,
            "calorimetrically_inferred_D_eff_interval_center_nm":inferred_deff,
            "dirty_xi_nm":xi,"phase_and_jump_equivalent_l_nm":[(v/d["dirty_prefactor"])**2/d["Pippard_nm"] for v in [phase_cal,thermal_fit]],
            "fit_gamma_ratio":(thermal_fit/phase_cal)**2,"normalized_phase_jump_tests":model,
            "fixed_T_field_modulation_aJ_per_ring_K":d["fixed_temperature_field_modulation_pJ_per_K"]*1e6/d["N"],
            "fixed_T_modulation_in_kB_per_ring":d["fixed_temperature_field_modulation_pJ_per_K"]*1e-12/(d["N"]*d["k_B_J_per_K"]),
            "thermal_sweep_to_transition_width":d["temperature_amplitude_mK"]/d["transition_width_mK"]}


def same(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
    if isinstance(x,bool):
        return type(y) is bool and x==y
    return math.isclose(x,y,abs_tol=1e-10,rel_tol=1e-10)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    d=json.loads((ROOT/"inputs.json").read_text(encoding="utf-8-sig"))
    out=calculate(d)
    dest=ROOT/"results.json"
    if p.parse_args().check:
        assert same(out,json.loads(dest.read_text(encoding="utf-8-sig")))
        print("3764 PASS: reported Al ring array, geometric bounds and parameter-eliminated thermal test")
    else:
        dest.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")