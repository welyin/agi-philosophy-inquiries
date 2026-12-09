"""Ga solar integral, independent probability cap, and response-function rank."""
import argparse
import itertools
import json
import math
import runpy
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf-8"))


def vacuum_cap(s12sq,sin_sq_dbl13):
    sin_sq13=(1-math.sqrt(1-sin_sq_dbl13))/2
    return (1-sin_sq13)**2*(1-2*s12sq*(1-s12sq))+sin_sq13**2


def compute():
    p=read("inputs.json")
    rows=p["components"]
    nominal,tl,th=p["table_total"]
    meas,dm=p["observed_combined"]
    lumi=p["luminosity"]
    phi=(2*lumi["I_MeV_cm2_s"]/lumi["Q_MeV"]-sum(a*rows[key][1] for a,key in
         zip(lumi["coeff_Be_CNO_B"],["Be7","CNO","B8"])))/(.980*(1-.088*lumi["pep_over_pp"]))
    x,dx=p["reactor"]["s12sq"]
    z,dz=p["reactor"]["sin2dbl13"]
    r0=(1-2*x)**2-4*x*(1-x)
    c=vacuum_cap(x,z)
    cup=max(vacuum_cap(x+i*dx,z+j*dz) for i,j in itertools.product((-1,1),repeat=2))
    runs={}
    b=p["haxton"]["MB22p_unosc_SNU"]
    ceilings={}
    for name,scale in p["source_multipliers"].items():
        pred=scale*nominal
        err_pred=(th if meas>pred else tl)*scale
        runs[name]={"prediction_SNU":pred,"pred_paper_error_box":[scale*(nominal-tl),scale*(nominal+th)],
                    "implied_difference_SNU_meas_minus_pred":meas-pred,
                    "independent_Gaussian_illustration_only":(meas-pred)/math.hypot(dm,err_pred)}
        ceilings[name]={"central_rate_upper_SNU":scale*c*b[0],
                        "rectangular_input_upper_SNU":scale*cup*(b[0]+b[2]),
                        "missing_uniform_survival_increment_to_reach_meas_lower":max(0.,
                        (meas-dm)/(scale*(b[0]+b[2]))-cup)}
    continuum=rows["B8"][2]+rows["CNO"][2]
    localized={}
    for key,scale in p["source_multipliers"].items():
        delta=(1-scale)*continuum
        localized[key]={"max_SNU_reduction":delta,"minimum_rate_SNU":nominal-delta,
                        "complement_fractional_enhancement_for_exact_compensation_upper":delta/(nominal-continuum)}
    cr=read(p["supplied_old_lines"])["line_energy_MeV_and_probability"]
    assert all(any(lo<=e*1000<=hi for lo,hi in p["Cr_bands_keV"]) for e,_ in cr)
    sigma,dsigma=p["haxton"]["pp_cm2"]
    pp=rows["pp"][1]*sigma*1e36
    return {"rounding":{"sum_printed_source_contributions":sum(v[2] for v in rows.values()),
                         "direct_products_SNU":{key:u[0]*u[1]*1e-10 for key,u in rows.items()}},
            "pp_luminosity_eq3_printed":phi,"fixed_global_scales_under_table":runs,
            "ratio_box_simple_endpoints":[(meas-dm)/(nominal+th),(meas+dm)/(nominal-tl)],
            "solar_day_audit":{"eq4_printed_radicand_in_vacuum":r0,"vacuum_cap_central":c,
                     "vacuum_cap_in_reactor_input_box":cup,"pp_unosc_SNU_at_table_flux":pp,
                     "pp_table_implied_weighted_P":rows["pp"][2]/pp,"pp_max_rate_given_central_inputs_SNU":pp*c,
                     "pp_max_rate_in_one_width_box_SNU":(rows["pp"][1]+.027e10)*(sigma+dsigma)*cup*1e36,
                     "model_assisted_all_sun_caps":ceilings},
            "localized_models_under_five_source_table":localized,
            "local_effect_only_if_narrow_support":{"continuum_total_upper_SNU":continuum,
                     "observed_detection_sigma_SNU":dm,"fraction_of_complete_weight_max":continuum/nominal}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=compute()
    if parser.parse_args().check:
        compare=runpy.run_path(str(HERE.parent/"3728"/"check.py"))["compare"]
        compare(result,read("results.json"))
        print("PASS 3731 table arithmetic, independent probability cap and local response null")
    else:
        print(json.dumps(result,indent=2))