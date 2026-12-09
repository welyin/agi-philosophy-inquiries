"""Sharp common-marginal bound for a binned optical phase reference, with postselection."""
import argparse
import cmath
import json
import math
import runpy
from pathlib import Path

BASE=Path(__file__).resolve().parent
def load(name):
    return json.loads((BASE/name).read_text(encoding="utf-8"))


def compute():
    cal=load("independent_inputs.json")
    bins=cal["S5a"][1:]
    h=bins[1][0]-bins[0][0]
    rows=[(x,p) for x,_,p in bins if p>0]
    norm=sum(p for _,p in rows)
    masses=[p/norm for _,p in rows]
    centers=[x+h/2 for x,_ in rows]
    low=[x for x,_ in rows]
    span=low[-1]+h-low[0]
    assert span < math.pi/2
    def countermonotone(cost):
        i,j=0,len(low)-1
        a,b=masses[0],masses[-1]
        average=0.
        while i<len(low) and j>=0:
            paired=min(a,b)
            average+=paired*cost(i,j)
            a-=paired
            b-=paired
            if a<1e-14:
                i+=1
                if i<len(low): a=masses[i]
            if b<1e-14:
                j-=1
                if j>=0: b=masses[j]
        return average
    def bin_cost(i,j):
        return math.cos(abs(low[i]-low[j])+h)
    # Concavity of cos(|x|+h) on the support gives the discrete supermodular inequality.
    swap_cert=[bin_cost(i,j)+bin_cost(i+1,j+1)-bin_cost(i,j+1)-bin_cost(i+1,j)
               for i in range(len(rows)-1) for j in range(len(rows)-1)]
    assert min(swap_cert)>0
    sharp=countermonotone(bin_cost)
    mids=countermonotone(lambda i,j:math.cos(centers[i]-centers[j]))
    phasor=sum(p*cmath.exp(1j*x) for p,x in zip(masses,centers))
    first=abs(phasor)
    axis=cmath.phase(phasor)
    marginal_bound=sum(p*min(math.cos(x-axis),math.cos(x+h-axis)) for p,x in zip(masses,low))
    v=cal["pilot_mean_visibility"]
    early=load("../3737/results.json")["fringes"]
    late=early["holdouts"][-1]["free_local_phase_and_offset"]
    early=early["train_local_phase_and_offset"]
    max_ratio=late["rounded_freq_T1_error_box_amplitude_bounds"][1]/early["rounded_freq_T1_error_box_amplitude_bounds"][0]
    moderate=load("../3738/independent_results.json")["twofold_scenario"]["predicted_rate_per_trial_proxy"]
    rare=load("../3736/inputs.json")["threefold_probability"]
    def n_detect(prob):
        return math.ceil(math.log(.05)/math.log1p(-prob/2))
    assert math.cos(span)< sharp <= mids<= 1+1e-12
    return {"bin_width_rad":h,"nonzero_bin_count":len(masses),"covered_angle_rad":span,"measured_locked_mass":norm,
            "within_bin_any_placement_marginal_modulus_lower":marginal_bound,
            "coupled_sum_or_difference_conservative_modulus_lower":2*marginal_bound**2-1,
            "center_phasor_abs":first,"independent_center_difference_modulus":first**2,
            "smallest_center_difference_modulus":mids,"sharp_infimum_allowing_within_bin_and_any_coupling":sharp,
            "maximal_difference_modulus":1,"minimum_adjacent_swap_certificate":min(swap_cert),
            "Cauchy_bound_if_both_corrected_marginal_phasors_ge_laser_visibility":2*v*v-1,
            "early_late_amplitude_ratio_nominal":late["amplitude_at_common_time"]/early["amplitude_at_common_time"],
            "early_late_amplitude_ratio_largest_allowing_old_box":max_ratio,
            "support_only_bound_for_selected_trials":math.cos(span),
            "max_fraction_selectable_in_extreme_opposite_bins":2*min(masses[0],masses[-1]),
            "n_unconditioned_probes_for_095_chance_to_observe_a_rare_flip":{"twofold_scenario":n_detect(moderate),
                  "threefold_reported":n_detect(rare),"zero_in_3600_iid_95_upper_flip_probability":-math.expm1(math.log(.05)/3600)},
            "tag_scheme_min_coherent_fraction_for_certified_local_errors":math.cos(2*cal["future_per_pulse_tag_abs_error_rad"])}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    r=compute()
    if p.parse_args().check:
        compare=runpy.run_path(str(BASE.parent/"3728"/"check.py"))["compare"]
        compare(r,load("independent_results.json"))
        print("PASS 3740 empirical phase marginal transport, postselection and pilot limits")
    else:
        print(json.dumps(r,indent=2))
