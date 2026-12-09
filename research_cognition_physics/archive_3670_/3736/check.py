"""Audit a two-rail Raman readout from the published instrument source tables."""
import argparse
import itertools
import json
import math
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent


def binomial_tail(n, count, p):
    probs = [math.comb(n,k)*p**k*(1-p)**(n-k) for k in range(n+1)]
    return sum(x for x in probs if x <= probs[count]*(1+1e-12))


def visibility_upper(g,h,matched=True):
    denominator = math.sqrt((g+1)*(h+1)) if matched else math.sqrt(g*h)+1
    return math.sqrt((g-1)*(h-1))/denominator


def critical_share(g,h,bright,dark):
    # C_Z+C_X > 1 iff f*g+(1-f)*h > (bright+3*dark)/2.
    return (h-(bright+3*dark)/2)/(h-g)


def compute(v):
    (g,dg),(h,dh) = [v["single_rail_g"][j] for j in "AB"]
    _,dark,dd,bright,db = v["Fig2d"]
    G = (bright+dark)/2
    obs = (bright-dark)/(bright+dark)
    a, b = v["rails"]["A"], v["rails"]["B"]
    def share(shift_a,shift_b,nkey="n_in_run"):
        def rate(x,shift):
            return x["eta"]*x["pr"]*(x[nkey][0]+shift*x[nkey][1])+x["dark_read"]
        a_mean, b_mean = rate(a,shift_a), rate(b,shift_b)
        return a_mean/(a_mean+b_mean)
    f = share(0,0)
    mean = 1+((g-1)*f+(h-1)*(1-f))/2
    amplitude = math.sqrt((g-1)*(h-1)*f*(1-f))
    cap = visibility_upper(g,h)
    fmax = share(1,-1)
    actual_c = (f*g+(1-f)*h)/G-1+obs
    # All extrema of this multiaffine witness inequality occur at chamber corners.
    worst_gap, worst_share = float("inf"), 1
    for gg,hh,pp,mm in itertools.product((g-dg,g+dg),(h-dh,h+dh),
                                         (bright-db,bright+db),(dark-dd,dark+dd)):
        worst_share = min(worst_share,critical_share(gg,hh,pp,mm))
        for ff in (share(-1,1),share(1,-1)):
            gap = (ff*gg+(1-ff)*hh-(pp+3*mm)/2)/((pp+mm)/2)
            worst_gap = min(worst_gap,gap)
    source = v["figure3"]
    basis = {x:source[x]["f_obs"] for x in "HVDL"}
    # Recover the integer denominator in a narrow neighborhood of the caption.
    records = {}
    for pol,fidelity in basis.items():
        caption = v["published_counts"][pol]
        near = [n for n in range(caption-1,caption+2) if abs(n*fidelity-round(n*fidelity))<1e-9]
        assert len(near) == 1
        n = near[0]
        item = source[pol]
        k = round(n*fidelity)
        records[pol] = {"n_source_fraction":n,"correct":k,"caption":caption,
                        "p_two_sided_fixed_model":binomial_tail(n,k,item["f_model"]),
                        "residual":fidelity-item["f_model"]}
    H=source["H"]
    hh=records["H"]
    hov = {f"{k}/110":binomial_tail(110,k,H["f_model"]) for k in (90,91)}
    best_p = binomial_tail(hh["n_source_fraction"],hh["correct"],H["hi_model"])

    # Two physical qubit channels fit all four actual fidelity centers.
    tx,ty = (2*basis[k]-1 for k in "DL")
    tz = basis["H"]+basis["V"]-1
    uz = basis["H"]-basis["V"]
    prep = [[tx,ty,2*basis["H"]-1],[tx,ty,1-2*basis["V"]]]
    norms = [math.sqrt(sum(w*w for w in x)) for x in prep]
    pos = [(1+sign*tz)**2-uz**2-(tx+sign*ty)**2 for sign in (1,-1)]
    assert max(norms)<=1 and min(pos)>=0
    recalc_average = {field:sum(source[j][field]*w for j,w in zip("HVDL",[1,1,2,2]))/6
                      for field in ("f_obs","f_model")}
    controls = sum(sum(x["pulse_fJ"])*1e-15 for x in (a,b))
    pred_means = [1+((i-1)*t+(j-1)*(1-t))/2 for i,j,t in itertools.product(
        (g-dg,g+dg),(h-dh,h+dh),(share(-1,1),share(1,-1)))]
    return {
      "model":{"unrestricted_intensity_cap":visibility_upper(g,h,False),
         "matched_write_cap":cap,"matched_cap_one_width_corners":[visibility_upper(g-dg,h-dh),visibility_upper(g+dg,h+dh)],
         "cap_optimal_read_A_fraction":(h+1)/(g+h+2),"observed_visibility":obs,
         "visibility_delta_quadrature_if_uncorrelated":2*math.hypot(dark*db,bright*dd)/(bright+dark)**2,
         "observed_half_sum":G,"conditional_read_A_share_locked":f,
         "model_half_sum_proxy_box":[min(pred_means),max(pred_means)],
         "observed_half_sum_marginal_box":[G-(db+dd)/2,G+(db+dd)/2],
         "conditional_read_A_share_unlocked":share(0,0,"n_red"),
         "conditional_read_A_one_width":[share(-1,1),fmax],
         "matched_locked_prediction_half_sum":mean,"matched_locked_prediction_visibility_no_extra_phase_noise":amplitude/mean,
         "if_lock_visibility_transfers_to_pair":[mean-amplitude*v["laser_visibility"],mean+amplitude*v["laser_visibility"]],
         "maximal_allowed_phase_coherence_lower_ratio_at_centers":obs/cap,
         "pair_visibility_minimum_in_one_width_input_output_box":
              ((bright-db)-(dark+dd))/((bright-db)+(dark+dd))/visibility_upper(g+dg,h+dh)},
      "intensity_entanglement_witness":{"required_read_A_share_below":critical_share(g,h,bright,dark),
         "worst_case_critical_share_single_width_box":worst_share,
         "sample_size_one_sided_Hoeffding_if_future_empirical_share_equals_proxy":math.ceil(
             math.log(1/.05)/(2*(worst_share-f)**2)),
         "physical_proxy_center_czz_plus_cxx":actual_c,"worst_proxy_box_excess_above_separable_bound":worst_gap},
      "source_table_checks":{"per_input":records,"H_caption_alternatives":hov,
         "four_rail_values_with_published_formula":recalc_average,
         "deposited_average_row":source["Average"],
         "H_two_sided_at_model_upper":best_p,"four_tests_Bonferroni_H_fixed_model":min(1,4*hh["p_two_sided_fixed_model"]),
         "F_obs_minus_model_weighted":source["Average"]["f_obs"]-source["Average"]["f_model"]},
      "matched_four_fidelities_qubit_maps":{"EB_prep":prep,"EB_prep_norms":norms,
          "coherent_diagonal_scaling":[tx,ty,tz],"coherent_displacement_z":uz,
          "coherent_two_choi_block_determinants_times_16":pos,
          "Choi_Bell_overlap_EB":(1+tz)/4,"Choi_Bell_overlap_other":(1+tx+ty+tz)/4},
      "resources":{"control_energy_per_fired_cycle_J":controls,
         "control_energy_per_detected_threefold_mean_J":controls/v["threefold_probability"],
         "hours_per_accepted_event_from_probability_and_period":v["trial_us"]*1e-6/v["threefold_probability"]/3600,
         "expected_threefold_in_effective_days":v["effective_days"]*86400/(v["trial_us"]*1e-6)*v["threefold_probability"],
         "mean_rail_energy_from_reported_lock_population_J":sum(v["planck"]*x["GHz"]*1e9*x["n_in_run"][0] for x in (a,b))}}


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("--check",action="store_true")
    r=compute(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    if cmd.parse_args().check:
        compare=runpy.run_path(str(HERE.parent/"3728"/"check.py"))["compare"]
        compare(r,json.loads((HERE/"results.json").read_text(encoding="utf-8")))
        print("PASS 3736 two-rail gain-independent visibility cap, held-out readouts and actual qubit data")
    else:
        print(json.dumps(r,indent=2))
