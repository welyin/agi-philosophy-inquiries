"""Sapphire CEvNS conditional holdout at the matched GALLEX-2 exposure."""
import argparse
import json
import math
import runpy
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent


def load(path):
    return json.loads((D/path).read_text(encoding="utf-8"))


def poisson_less(k, mean):
    """P(X<k): log terms keep the threshold power calculation well-scaled."""
    return math.fsum(math.exp(-mean+j*math.log(mean)-math.lgamma(j+1)) for j in range(k))


def equal_errors_design(ratio, target):
    # For a given k the smallest A mean meeting its error budget is increasing in k.
    # Reject B iff the number of source events is at least k.
    for k in range(1,1500):
        lo,hi = k/3., k+12*math.sqrt(k)+20
        for _ in range(42):
            mid=(lo+hi)/2
            if poisson_less(k,mid)>target:
                lo=mid
            else:
                hi=mid
        false_A=1-poisson_less(k,hi*ratio)
        if false_A <= target:
            return {"classify_A_if_n_at_least":k,"A_mean_min":hi,"B_mean":hi*ratio,
                    "false_B_when_A":poisson_less(k,hi),"false_A_when_B":false_A}
    raise ArithmeticError("predefined search range too short")


def compute():
    p=load("inputs.json")
    source=load(p["old_source"])
    old=load(p["old_es"])
    sk=old["tree_weak_angle_sin_squared"]
    example=old["whole_spectrum"]
    y=example["total_rate_ratio_for_active_P0p8"]
    rho=(y-.8)/.2
    geom,cr,ro=p["geometry"],p["materials"],p["readout"]
    lines=old["line_energy_MeV_and_probability"]
    sec=source["days_to_s"]
    lifetime=source["half_life_days"]*sec/math.log(2)
    delay=source["second_runs"][0][0]*sec
    g=geom["source2_approx_path_cm"]/geom["volume_cm3"]
    flux=g*source["v_BNL"][1][0]*1e15*math.exp(-delay/lifetime)
    fluences={"2p27h":flux*lifetime*(-math.expm1(-ro["demonstrated_net_h"]*3600/lifetime)),
              "1_half_life":flux*lifetime*.5,"all_remaining_decays":flux*lifetime}
    n_formula=cr["sapphire_g"] /cr["formula_g_mol"] * cr["NA"]
    # Kernel normalized to cross section per nucleus per eV. M,E are in GeV.
    prefactor=p["weak"]["GF_GeV_inverse2"]**2*p["weak"]["hbarc_GeV_cm"]**2/(4*math.pi)
    nodes,weights=np.polynomial.legendre.leggauss(80)
    ends={}
    def area(a,b,sigma):
        result=np.zeros(2)
        for name,z,n,number,atomic_u in cr["atoms"]:
            mass=(atomic_u*cr["mass_unit_MeV"]-z*.51099895)/1000
            weak_charge=n-(1-4*sk)*z
            scale=prefactor*weak_charge**2*mass*1e-9
            endlist=[]
            for E,prob in lines:
                energy=E/1000
                top=2*energy**2/(mass+2*energy)*1e9
                endlist.append(top)
                if sigma==0:
                    left,right=max(0.,a),min(b,top)
                    integ=max(0.,right-left)*(1-(left+right)/(2*top))
                else:
                    t=(1+nodes)*top/2
                    eps=np.array([.5*(math.erfc((a-i)/(math.sqrt(2)*sigma))
                                    -math.erfc((b-i)/(math.sqrt(2)*sigma))) for i in t])
                    integ=top/2*(weights@((1-t/top)*eps))
                result[int(E<.6)] += n_formula*number*prob*scale*integ
            ends[name]=endlist
        return result
    def as_counts(ar):
        return {tag:fluence*float(sum(ar)) for tag,fluence in fluences.items()}
    thr,noise=ro["threshold_eV"],ro["noise_eV"]
    all_true=area(0,600,0)
    sharp=area(thr,ro["upper_eV"],0)
    blurred=area(thr,ro["upper_eV"],noise)
    winrows=np.array([area(a,b,noise) for a,b in ro["other_windows_eV"]])
    rowfrac=winrows/winrows.sum(axis=1)[:,None]
    scancount=[as_counts(area(thr+i*ro["threshold_error_eV"],ro["upper_eV"],noise+j*ro["noise_error_eV"]))["1_half_life"]
               for i in (-1,1) for j in (-1,1)]
    design=equal_errors_design(y,p["one_sided_error"])
    counts=as_counts(blurred)
    old_point=load("../3728/inputs.json")["conditions"]["point"]
    old_alt=load(p["old_example"])["spectrometers"]["sharp"]["alternative"]
    groups=lambda v: np.array([v[0]+v[1],v[2]+v[3]])
    harder_ratio=(blurred @ groups(old_alt))/(blurred @ groups(old_point))
    d_source=source["v_BNL"][1][1]/source["v_BNL"][1][0]
    d=(1-y)/(1+y)
    d_rest=((1-d_source)-y*(1+d_source))/((1-d_source)+y*(1+d_source))
    es=runpy.run_path(str(D.parent/"3728"/"independent_check.py"))
    ek=es["row"](*p["held_electron_window_MeV"]).sum(axis=0)
    rho_hold=ek[1]/ek[0]
    coef=np.array([(1-rho_hold)/(1-rho),(rho_hold-rho)/(1-rho)])
    ge=load("../3727/results.json")["source_2"]["ge_over_daughter"]
    assert np.allclose(coef@[y,1],.8+.2*rho_hold,rtol=2e-9)
    assert np.linalg.matrix_rank(rowfrac)==2
    return {"exposure":{"mean_geometric_factor_cm_minus2":g, "flux_at_day_3p95_cm_minus2_s":flux,"fluences_cm_minus2":fluences},
            "kinematics":{"endpoints_eV_by_atom_in_the_6_line_order":ends,
               "ideal_zero_threshold_target_area_cm2":float(sum(all_true)),
               "folded_target_area_cm2_per_flux_high_low":blurred.tolist(),
               "high_low_weight_of_two_extra_windows":rowfrac.tolist(),
               "extra_windows_unosc_half_life_counts":(winrows.sum(axis=1)*fluences["1_half_life"]).tolist()},
            "signals":{"A_zero_threshold_max":as_counts(all_true),"A_sharp_threshold":as_counts(sharp),
               "A_Gaussian_reconstruction":counts, "B_Gaussian_reconstruction":{k:v*y for k,v in counts.items()},
               "A_half_life_range_threshold_noise_corners":[min(scancount),max(scancount)],
               "equal_prior_minimum_error_1crystal_half_life":.5*(1+math.exp(-counts["1_half_life"])-math.exp(-y*counts["1_half_life"])),
               "equal_prior_minimum_error_1crystal_all_decays":.5*(1+math.exp(-counts["all_remaining_decays"])-math.exp(-y*counts["all_remaining_decays"])),
               "P_any_accepted_A_in_all_remaining":-math.expm1(-counts["all_remaining_decays"])},
            "ideal_5_percent":{**design,"equivalent_kg_same_kernel_halflife":cr["sapphire_g"]/1000*design["A_mean_min"]/counts["1_half_life"],
               "equivalent_kg_same_kernel_until_exhaustion":cr["sapphire_g"]/1000*design["A_mean_min"]/counts["all_remaining_decays"],
               "max_single_relative_scale_half_width_strict":d,
               "max_remaining_scale_half_width_with_daughter_error":d_rest},
            "joint":{"optional_3728_group_dependent_alt_over_point_NC":harder_ratio,"training_ES_other_over_e":rho,"holdout_ES_other_over_e":rho_hold,
               "held_ES_prediction_weights_on_ES_train_and_NC":coef.tolist(),
               "held_ES_pure_e_normalized_A_B":[.8+.2*rho_hold,y],
               "conditional_Ga_scale_from_cr2_for_A_B":[ge/.8,ge/y] }}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    out=compute()
    if parser.parse_args().check:
        compare=runpy.run_path(str(D.parent/"3728"/"check.py"))["compare"]
        compare(out,load("results.json"))
        print("PASS 3729 matched sapphire recoil, energy windows, Poisson power, ES/Ge holdouts")
    else:
        print(json.dumps(out,indent=2))