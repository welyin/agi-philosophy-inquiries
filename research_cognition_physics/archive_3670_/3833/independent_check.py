"""Independent threshold, orbital degeneracy and signed energy checks."""

import argparse
import itertools
import json
import math
from pathlib import Path

BASE=Path(__file__).resolve().parent


def tail(x):
    return math.erfc(x/math.sqrt(2))/2


def classifier(step,sigma,p,t):
    plus = p*tail((t-step)/sigma)
    neg = p*tail((t+step)/sigma)
    zero = (1-p)*tail(t/sigma)
    accepted = plus+neg+2*zero
    return {
        "threshold_mHz":t, "accepted_fraction":accepted,
        "wrong_three_way_decision_fraction":2*zero+p*(1-tail((t-step)/sigma)),
        "wrong_spin_among_threshold_accepted":(zero+neg)/accepted,
        "cycles_until_first_accept_inverse_fraction":1/accepted,
    }


def energy_bounds(src, sign, mult):
    center, err = src["axial_step_mHz"]
    measured = [center-mult*err,center+mult*err]
    b, db = src["independent_B2_mT_per_mm2"]
    q = src["reported_cyclotron_step_mHz"]
    dq = src["cyclotron_step_print_rounding_half_mHz"]
    qrange = [(q-dq)*(1-mult*db/b),(q+dq)*(1+mult*db/b)]
    fp = src["cyclotron_MHz"]
    dfp = src["showing_precision_cyclotron_half_MHz"]
    frange = [fp-dfp,fp+dfp]
    target = sign*src["spin_drive_MHz"]
    # The range below contains every integer j that could lie at the
    # resonance. Beyond it the signed energy is further from the drive.
    possible_j = [(target/f+s/x)/2 for f,s,x in itertools.product(frange,measured,qrange)]
    imin, imax = math.floor(min(possible_j))-1, math.ceil(max(possible_j))+1
    distances = []
    for j in range(imin,imax+1):
        energy = [f*(2*j-s/x) for f,s,x in itertools.product(frange,measured,qrange)]
        lo, hi = min(energy),max(energy)
        distances.append((max(lo-target,target-hi,0),j,[lo,hi]))
    gap, j, band = min(distances)
    return {"multiplier":mult,"nearest_cyclotron_change":j,"signed_energy_MHz_interval":band,
            "RF_energy_discrepancy_MHz_lower_after_relaxing_magnetron_integer":gap}


def calculate(data):
    src, ex = data["same_antiproton"],data["orbital_example"]
    step = src["axial_step_mHz"][0]
    sigma = src["rms_difference_mHz"][0]
    p = src["flip_probability"][0]
    fc,fm = src["cyclotron_MHz"],src["magnetron_MHz"]
    qc = src["reported_cyclotron_step_mHz"]
    qm = qc*fm/fc
    j = ex["jump_n_plus"]
    k = round((step-j*qc)/qm)
    orb = j*qc+k*qm
    energy_MHz = j*fc-k*fm
    initial = [ex["initial_n_plus"],ex["initial_n_minus"]]
    final = [initial[0]+j,initial[1]+k]
    assert min(final)>=0
    mhz_mk = data["h_J_s"]*1e9/data["k_B_J_per_K"]
    energies = [mhz_mk*((v[0]+0.5)*fc+(v[1]+0.5)*fm) for v in (initial,final)]
    assert max(energies)<src["max_radial_energy_abs_sum_mK"]
    t_opt = step/2 + sigma*sigma/step*math.log(2*(1-p)/p)
    assert round(t_opt)==src["thresholds_mHz"][0]
    triples = [classifier(step,sigma,p,t) for t in src["thresholds_mHz"]]
    assert triples[1]["wrong_spin_among_threshold_accepted"]<0.001
    def endpoints(pair):
        value, error = pair
        return (value-error,value+error)
    acceptance = [classifier(a,b,c,190)["accepted_fraction"] for a,b,c in
                  itertools.product(endpoints(src["axial_step_mHz"]),
                                    endpoints(src["rms_difference_mHz"]),
                                    endpoints(src["flip_probability"]))]
    observed = src["observed_acceptance_at_190mHz"][0]
    assert min(acceptance)<observed<max(acceptance)
    veto = data["prospective_radial_veto"]
    b, db = src["independent_B2_mT_per_mm2"]
    q_max = (qc+src["cyclotron_step_print_rounding_half_mHz"])*(1+db/b)
    ratio_max = (fm+veto["magnetron_frequency_print_half_MHz"])/(fc-src["showing_precision_cyclotron_half_MHz"])
    s_max = q_max*(veto["max_abs_delta_n_plus"]+ratio_max*veto["max_abs_delta_n_minus"])
    assert s_max<src["thresholds_mHz"][0]
    nmag = round(src["spin_drive_MHz"]/fm)
    return {
        "optimal_three_way_threshold_mHz":t_opt, "Gaussian_histogram_thresholds":triples,
        "acceptance_at_190mHz":{"published":observed,"central_fit_minus_measured":triples[1]["accepted_fraction"]-observed,
                                 "quoted_parameter_box_corner_span":[min(acceptance),max(acceptance)]},
        "prospective_radial_veto_maximum_physical_step_mHz":s_max,
        "three_cyclotron_only_step_mHz":3*qc,
        "equal_prior_best_single_read_error_spin_vs_three_cyclotron":tail(abs(3*qc-step)/(2*sigma)),
        "two_mode_orbital_readout":{"delta_n_plus":j,"delta_n_minus":k,"conditional_axial_step_mHz":orb,
            "difference_from_fitted_spin_step_mHz":orb-step,"positive_radial_energy_change_over_h_MHz":energy_MHz,
            "missing_energy_if_one_resonant_quantum_MHz":energy_MHz-src["spin_drive_MHz"],
            "net_radial_energy_change_mK":mhz_mk*energy_MHz,"initial_final_absolute_radial_energy_sums_mK":energies,
            "single_dataset_total_variation_upper_independent_Gaussian_differences":
            abs(orb-step)*math.sqrt(src["analysis_cycles"]*p)/(2*sigma)},
        "signed_one_quantum_energy_test":{
            "absorbed":[energy_bounds(src,1,m) for m in (0,1,2)],
            "emitted":[energy_bounds(src,-1,m) for m in (0,1,2)],
            "near_emission_magnetron_only_example":{"delta_n_minus":nmag,
                "positive_axial_step_mHz":nmag*qm,"signed_energy_over_h_MHz":-nmag*fm}
        }
    }


def sig(x):
    if isinstance(x,dict):
        return {k:sig(v) for k,v in x.items()}
    if isinstance(x,list):
        return [sig(v) for v in x]
    return float(format(x,".11g")) if isinstance(x,float) else x


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=sig(calculate(json.loads((BASE/"independent_inputs.json").read_text(encoding="utf-8"))))
    file=BASE/"independent_results.json"
    if args.check:
        if out!=json.loads(file.read_text(encoding="utf-8")):
            raise SystemExit("3833 independent results differ")
        print("3833 independent check passed")
    else:
        file.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
