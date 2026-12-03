"""Real antihydrogen escapes, and a finite magnetic-work compensation for two levels."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))


def release_test():
    """A third bias class tests an affine local log-odds model in the NOMINAL knob."""
    rel = CFG["release"]
    bg = rel["background_per_trial_up_down"]
    rows = {b:(rep,up,down,early) for b,rep,up,down,early in rel["rows"]}
    ell = {}
    var = {}
    for b in (-1, 0, 1):
        rep,u,d,_ = rows[b]
        ell[b] = math.log(d/u)
        # Recover integer raw events only for the displayed, rounded corrections.
        nu,nd = [round(v+rep*f) for v,f in zip((u,d),bg)]
        assert abs(nu-rep*bg[0]-u) < .051 and abs(nd-rep*bg[1]-d) < .051
        var[b] = nu/u**2 + nd/d**2
    model_odds = math.exp((ell[-1]+ell[1])/2)
    actual_odds = math.exp(ell[0])
    middle_loss_check = ell[0]-(ell[-1]+ell[1])/2
    # A response in each state can be monotone at ALL biases while the mixture
    # exactly equals a single monotone response for an unsplit sample.
    def sigmoid(z):
        return 1/(1+math.exp(-z))
    shift = CFG["example"]["hidden_split_logit"]
    blinded = []
    for t in (-1.,0.,1.):
        probabilities = [sigmoid(t-shift),sigmoid(t+shift)]
        unsplit_response = sum(probabilities)/2
        assert abs(unsplit_response-(1-(sigmoid(-t-shift)+sigmoid(-t+shift))/2))<1e-13
        blinded.append([t,*probabilities,unsplit_response])
    return {"observed_down_up_odds_at_nominal_zero":actual_odds,
            "geometric_mean_prediction_at_zero":model_odds,
            "log_observed_over_prediction":middle_loss_check,
            "delta_method_counting_only_sigma_log_residual":math.sqrt(var[0]+(var[-1]+var[1])/4),
            "synthetic_monotone_hidden_split":[dict(zip(("knob","c","d","untagged"),row)) for row in blinded]}


def magnetic_test():
    ex = CFG["example"]
    electron = ex["electron_MHz_T"]*1e6
    proton = ex["proton_MHz_T"]*1e6
    splitting = CFG["hyperfine"]["MHz"][0]*1e6
    total = electron+proton
    k = (electron-proton)/total
    ell = splitting/total
    b0 = k*ell/math.sqrt(1-k*k)
    q = CFG["release"]["one_g_field_T"]
    midpoint = math.hypot(b0,k*q/2)
    slope_d = (electron-proton)/2
    def work_c(mid,width):
        denominator = math.hypot(ell,mid+width/2)+math.hypot(ell,mid-width/2)
        return total*mid*width/denominator
    def difference(mid,width):
        return work_c(mid,width)-slope_d*width
    err = ex["midpoint_error_T"]
    min_b = midpoint-q/2-err
    bound = err*q*total/2*ell**2/math.hypot(min_b,ell)**3
    dr = [difference(midpoint+x,q) for x in (-err,err)]
    assert max(abs(x) for x in dr)<bound
    for width in (-.1,-q,0,q,.01,.1):
        m=math.hypot(b0,k*width/2)
        assert m>abs(width)/2 and abs(difference(m,width))<4e-6
        # Independent finite differences of the two absolute Breit-Rabi energies.
        def difference_levels(field):
            return (splitting + (electron-proton)*field - math.hypot(splitting,total*field))/2
        assert abs(difference_levels(m+width/2)-difference_levels(m-width/2))<5e-6
    gap = abs(difference_levels(midpoint))
    energy_fraction = gap / ex["rounded_neutral_rest_frequency_Hz"]
    return {"ell_T":ell,"k":k,"magic_at_zero_width_T":b0,"matched_midpoint_T":midpoint,
            "finite_width_shift_nT":(k*q/2)**2/(midpoint+b0)*1e9,
            "one_g_magnetic_work_d_over_h_Hz":slope_d*q,
            "mismatch_at_fixed_zero_width_midpoint_Hz":difference(b0,q),
            "mismatch_at_1T_Hz":difference(ex["comparison_field_T"],q),
            "midpoint_error_actual_interval_Hz":dr,"midpoint_error_rigorous_bound_Hz":bound,
            "relative_one_g_bound":bound/(slope_d*q),
            "c_minus_d_internal_gap_abs_at_midpoint_Hz":gap,
            "internal_gap_fraction_of_rest_energy":energy_fraction,
            "unit_weight_internal_gap_gravity_work_over_h_Hz":slope_d*q*energy_fraction}


def clean(x):
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list): return [clean(v) for v in x]
    if isinstance(x,float): return float(format(x,'.12g'))
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    values={"round":2559,"real_release_counts_and_hidden_split":release_test(),"finite_field_model":magnetic_test()}
    out=json.dumps(clean(values),sort_keys=True,indent=2)+"\n"
    path=ROOT/"results.json"
    if parser.parse_args().check:
        if path.read_text(encoding="utf-8")!=out: raise SystemExit("2559 result drift")
    else:
        path.write_text(out,encoding="utf-8")
    print("2559 main",hashlib.sha256(out.encode()).hexdigest()[:12])
