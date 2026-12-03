"""Independent target clock transfer and sharp direction counts after two moment reads."""
import argparse
import hashlib
import json
from math import exp, expm1, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def exposure(window, rate):
    early, late = window
    return exp(-rate*early) * -expm1(-rate*(late-early)) / rate


def material_transfer(cfg, target):
    clock = 1 / cfg["muon_lifetime_us_as_used_in_musr"]
    windows = cfg["clock_windows_us"]
    whole = cfg["twist_whole_window_us"]
    def retention(window, rate_ms):
        return exposure(window, clock + rate_ms/1000) / exposure(window, clock)
    def row(record):
        rate, stat, syst = record
        d = windows[-1][0] - windows[0][0]
        factors = [retention(window, rate) for window in windows]
        ratio = factors[-1]/factors[0]
        assert abs(ratio-exp(-rate*d/1000)) < 5e-15
        loss = lambda r: 10000*(1-retention(whole, r))
        return dict(retention_each_clock=factors, late_over_early=ratio,
                    loss_whole_in_1e_minus4=loss(rate),
                    loss_box_stat_plus_sys=[loss(rate-stat-syst), loss(rate+stat+syst)],
                    ratio_box_stat_plus_sys=[exp(-d*(rate+stat+syst)/1000),
                                             exp(-d*(rate-stat-syst)/1000)])
    result = {key: row(target[key]) for key in ("musr","twist")}
    printed = target["printed_loss_in_1e_minus4"]
    assert round(result["twist"]["loss_whole_in_1e_minus4"]) == printed
    lo, hi = result["musr"]["loss_box_stat_plus_sys"]
    assert lo < printed < hi
    result["twist_printed_loss_in_1e_minus4"] = printed
    return result


def tracker_transfer(table, den, num):
    train = [table[k] for k in ("1a","1b","1c")]
    test = table["1d"]
    def transfer(sign):
        numerator = sum(r[num][0]+sign*r[num][1] for r in train)
        denominator = sum(r[den][0]-sign*r[den][1] for r in train)
        return (test[den][0]+sign*test[den][1])*numerator/denominator
    actual, half_digit = test[num]
    predicted = [transfer(-1),transfer(1)]
    printed = [actual-half_digit,actual+half_digit]
    return dict(predicted_million=transfer(0), printed_million=actual,
                predicted_printing_box_million=predicted, held_out_printing_box_million=printed,
                boxes_intersect=max(printed[0],predicted[0]) <= min(printed[1],predicted[1]))


def tree_control(cfg, targets):
    alpha = json.loads((HERE/cfg["tree_direction_contact"]).read_bytes())["angular_target_abs_alpha"]
    scale = 2**cfg["tree_fair_bits"]
    out = {}
    for material, rows in targets.items():
        gain = rows["musr"]["late_over_early"]
        flips = round((1-gain)*scale/2)
        realized = 1-2*flips/scale
        assert abs(realized-gain) <= 1/scale
        out[material] = dict(flip_words=flips, total_words=scale, ratio=realized,
                             largest_contact_asymmetry_error=alpha*abs(realized-gain))
    return out


def blind_direction(cfg, targets):
    test = cfg["constructed_challenge"]
    weights = test["equal_share_weight_magnitudes"]
    axis = test["absolute_cos_theta"]
    endpoint = test["massless_endpoint_MeV"]
    # TWIST A5 uses w = a |a|, a = cos(theta) (2x-1)/(3-2x).
    momenta = []
    for weight in weights:
        asymmetry = sqrt(weight)/axis
        x = (1+3*asymmetry)/(2*(1+asymmetry))
        assert abs((axis*(2*x-1)/(3-2*x))**2-weight) < 1e-14
        momentum = endpoint*x
        assert 31 < momentum < 52 and momentum*axis > 14
        assert 10 < momentum*sqrt(1-axis**2) < 38
        momenta.append(momentum)
    v = [weights[2]-weights[1], weights[0]-weights[2], weights[1]-weights[0]]
    v = [x/v[0] for x in v]
    assert abs(sum(v)) < 1e-13 and abs(sum(x*w for x,w in zip(v,weights))) < 1e-13
    transfer = targets[test["material"]]["musr"]["retention_each_clock"]
    fractions = [exposure(w, 1/cfg["muon_lifetime_us_as_used_in_musr"])
                 for w in cfg["clock_windows_us"]]
    fractions = [x/sum(fractions) for x in fractions]
    # Conditional on a count in these three windows. Each row holds three forward cells.
    totals = [[q/3]*3 for q in fractions]
    forward = [[t*(1+sqrt(w)*factor)/2 for t,w in zip(total,weights)]
               for total,factor in zip(totals, transfer)]
    slopes = [[sign*entry for entry in v] for sign in (0,-1,1)]
    intervals = [sorted((-f/s,(t-f)/s))
                 for row,ns,ss in zip(forward,totals,slopes)
                 for f,t,s in zip(row,ns,ss) if s]
    bounds = [max(a for a,_ in intervals),min(b for _,b in intervals)]
    def invariants(f):
        return ([sum(row) for row in f], [sum(w*x for w,x in zip(weights,row)) for row in f],
                [sum(row[i] for row in f) for i in range(3)], f[0])
    def altered(delta):
        modified = [[f+delta*s for f,s in zip(row,slope)] for row,slope in zip(forward,slopes)]
        for u,z in zip(invariants(forward),invariants(modified)):
            assert max(abs(a-b) for a,b in zip(u,z)) < 1e-13
        for row, ns in zip(modified,totals):
            assert all(-1e-14 <= f <= n+1e-14 for f,n in zip(row,ns))
        return modified[-1][1]/totals[-1][1]
    endpoints = sorted(altered(d) for d in bounds)
    assert endpoints[0] < 1e-12 and endpoints[1] > 1-1e-12
    return dict(momentum_representatives_MeV_c=momenta, window_shares=fractions,
                signed_transfer_direction=v, delta_sharp=bounds,
                baseline_forward_cond_middle_energy_late=altered(0),
                sharp_forward_cond_middle_energy_late=[0,1])


def cleaned(obj):
    if isinstance(obj,float):
        return float(format(obj,".12g"))
    if isinstance(obj,list):
        return [cleaned(i) for i in obj]
    if isinstance(obj,dict):
        return {k:cleaned(v) for k,v in obj.items()}
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts = parser.parse_args()
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    materials = {k: material_transfer(cfg,v) for k,v in cfg["target_rates_per_ms"].items()}
    table = cfg["tracker_table_9_1_millions_and_last_digit_half_width"]
    ring = {key: tracker_transfer(table,i,j) for key,i,j in [
        ("time_given_quality",0,1), ("hard_given_late",1,2), ("hard_and_late_given_quality",0,2)]}
    assert ring["hard_given_late"]["boxes_intersect"] and not ring["time_given_quality"]["boxes_intersect"]
    assert not ring["hard_and_late_given_quality"]["boxes_intersect"]
    answer = cleaned(dict(material=materials, tracker_1d_held_out=ring,
                          finite_tree_sign_control=tree_control(cfg,materials),
                          constructed_exact_ambiguity=blind_direction(cfg,materials)))
    raw = (json.dumps(answer,sort_keys=True,indent=2)+"\n").encode()
    target = HERE/"results.json"
    if opts.check:
        assert target.read_bytes() == raw, "stored results differ"
    else:
        target.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
