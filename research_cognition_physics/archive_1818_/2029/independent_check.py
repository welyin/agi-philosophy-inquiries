"""Fixed-temperature n/p kinetics with energy-resolved forward/reverse tag tests."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DELTA = 1.29333236         # MeV
ME = 0.51099895            # MeV
T = 1.0                    # MeV
TAU = 877.83               # s, conditional vacuum beta calibration
WINDOWS = [(q, q+.5) for q in (.5,1.5,2.5,3.5,4.5)]
STRENGTH = .8


def fd(energy):
    return 1/(math.exp(energy/T)+1)


def kernel(e, q):
    return e*math.sqrt(max(0,(e-ME)*(e+ME)))*q*q


def integrate(fn, lo, hi, n):
    step = (hi-lo)/n
    odd = math.fsum(fn(lo+j*step) for j in range(1,n,2))
    even = math.fsum(fn(lo+j*step) for j in range(2,n,2))
    return step/3*(fn(lo)+fn(hi)+4*odd+2*even)


def thermal_rates(n):
    def rates(u, channel, reverse):
        # A square-root kinetic-energy coordinate removes the endpoint cusp.
        if channel=="nu":
            q = u
            e = q+DELTA
            jac = 1
            occup = fd(e)*(1-fd(q)) if reverse else fd(q)*(1-fd(e))
        else:
            e = ME+u*u
            jac = 2*u
            if channel=="positron":
                q = e+DELTA
                occup = fd(q)*(1-fd(e)) if reverse else fd(e)*(1-fd(q))
            else:
                q = DELTA-e
                if channel=="vacuum":
                    occup = 1
                else:
                    occup = fd(e)*fd(q) if reverse else (1-fd(e))*(1-fd(q))
        return jac*kernel(e,q)*occup
    def one(channel, upper, reverse=False):
        return integrate(lambda u:rates(u,channel,reverse),0,upper,n)
    decay_upper = math.sqrt(DELTA-ME)
    norm = 1/(TAU*one("vacuum",decay_upper))
    channels = {"nu":60.0,"positron":math.sqrt(60.0),"decay":decay_upper}
    return norm, [norm*sum(one(k,v,reverse) for k,v in channels.items()) for reverse in (False,True)]


def bin_moments(window,n):
    def values(q):
        f, e = fd(q), fd(q+DELTA)
        g = f*(1-f)
        w = kernel(q+DELTA,q)
        return (q*q*g, q**3*g, w*(1-e)*g, w*e*g,
                w*f*(1-e), w*e*(1-f), q*w*(1-e)*g, q*w*e*g)
    return [integrate(lambda q:values(q)[i],*window,n) for i in range(8)]


def det(matrix):
    if len(matrix)==1:
        return matrix[0][0]
    return math.fsum((-1)**j*a*det([row[:j]+row[j+1:] for row in matrix[1:]])
                     for j,a in enumerate(matrix[0]))


def null_design(moments, count):
    # Cofactors of any m by (m+1) matrix form a right null vector.
    m = count-1
    cols = moments[:count]
    matrix = [[column[i] for column in cols] for i in range(m)]
    raw = [(-1)**j*det([row[:j]+row[j+1:] for row in matrix]) for j in range(count)]
    scale = max(abs(c) for c in raw)
    assert scale > 0
    return [STRENGTH*c/scale for c in raw]


def calculate(n):
    norm, base = thermal_rates(n)
    xeq = base[1]/sum(base)
    target_odds = math.exp(-DELTA/T)
    assert abs(base[1]/base[0]-target_odds)<1e-13
    cols = [bin_moments(w,n//4) for w in WINDOWS]
    comparisons = {}
    for size in (3,5):
        coeff = null_design(cols,size)
        weights = [math.fsum(c*col[i] for c,col in zip(coeff,cols)) for i in range(8)]
        assert max(abs(w) for w in weights[:size-1]) < 1e-11
        chosen = []
        for sign in [1,-1]:
            forward = base[0]+sign*norm*weights[2]
            reverse = base[1]-sign*norm*weights[3]
            steady = reverse/(forward+reverse)
            after_one = steady+(xeq-steady)*math.exp(-forward-reverse)
            ratios = [(col[5]-sign*c*col[3])/(col[4]+sign*c*col[2]) for c,col in zip(coeff,cols)]
            heat = norm*sign*(xeq*weights[6]+(1-xeq)*weights[7])
            chosen.append({"rates_np_pn_per_s":[forward,reverse],"stationary_fraction":steady,
                           "neutron_fraction_at_one_second_from_thermal":after_one,
                           "nu_e_energy_to_matter_MeV_per_baryon_s_at_thermal_fraction":heat,
                           "resolved_reverse_over_forward":ratios})
        comparisons[f"{size}_windows"] = {"coefficients_plus":coeff,"branches_plus_minus":chosen}
    five = comparisons["5_windows"]["branches_plus_minus"]
    assert abs(five[0]["stationary_fraction"]-xeq)<1e-12
    contrast = [abs(math.log(y/z)) for y,z in zip(five[0]["resolved_reverse_over_forward"],
                                                 five[1]["resolved_reverse_over_forward"])]
    minimum = 2*math.atanh(STRENGTH*(1-fd(WINDOWS[0][0])))
    assert max(contrast)>minimum
    times = {"UCNtau_bottle":[877.83,.22,.20,.17],"proton_beam":[887.7,1.2,1.9,1.9],
             "electron_beam":[877.2,1.7,4.0,3.6]}
    intervals = {name:[mean-2*(stat+minus),mean+2*(stat+plus)]
                 for name,(mean,stat,plus,minus) in times.items()}
    return {"parameters_MeV":[T,DELTA,ME],"windows_MeV":WINDOWS,"rates_np_pn_per_s":base,
            "vacuum_to_weak_kernel_norm_per_s_MeV5":norm,"equilibrium_fraction":xeq,
            "reverse_to_forward":target_odds,**comparisons,
            "largest_signed_pair_bin_log_ratio_abs":max(contrast),
            "permitted_universal_max_bin_logratio_lower":minimum,
            "experimental_lifetimes_s_stat_plus_minus_sys":times,"two_component_width_boxes_s":intervals,
            "beta_fraction_if_all_proton_beam_bottle_difference_is_a_hidden_branch":times["UCNtau_bottle"][0]/times["proton_beam"][0],
            "separation_of_bottle_and_proton_boxes_s":intervals["proton_beam"][0]-intervals["UCNtau_bottle"][1]}


def round_result(value):
    if isinstance(value,float):
        return float(format(value,".8g"))
    if isinstance(value,(list,tuple)):
        return [round_result(v) for v in value]
    if isinstance(value,dict):
        return {k:round_result(v) for k,v in value.items()}
    return value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    res=calculate(4096)
    coarse=calculate(2048)
    assert max(abs(x-y) for x,y in zip(res["rates_np_pn_per_s"],coarse["rates_np_pn_per_s"])) < 4e-10
    assert abs(res["largest_signed_pair_bin_log_ratio_abs"]-coarse["largest_signed_pair_bin_log_ratio_abs"]) < 1e-10
    payload=json.dumps(round_result(res),indent=2,ensure_ascii=False)+"\n"
    if args.check:
        assert json.loads((HERE/"independent_results.json").read_bytes()) == json.loads(payload)
    else:
        (HERE/"independent_results.json").write_text(payload,encoding="utf8")
    print("2029 independent",hashlib.sha256(payload.encode()).hexdigest()[:12])
