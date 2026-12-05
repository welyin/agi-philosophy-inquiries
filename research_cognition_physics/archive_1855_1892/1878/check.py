"""Guarded vacancy propagation on one physical chain. Check the full local Fock gate."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def rank(words):
    pivots={}
    for element in words:
        v=element
        while v:
            bit=v.bit_length()-1
            if bit not in pivots:
                pivots[bit]=v
                break
            v^=pivots[bit]
    return len(pivots)


def area_click(member,exposure,source_on):
    # Four binary occupations. Only the member at the fixed launch site starts empty.
    initial=sum(1<<i for i in range(1,4) if member[i])
    state=np.eye(16,dtype=complex)[:,initial]
    for edge in range(3):
        if not (member[edge] and member[edge+1]) or (edge==0 and not source_on):
            continue
        theta=math.pi/2*max(0,min(1,exposure-edge))
        cosine,sine=math.cos(theta),math.sin(theta)
        left,right=1<<edge,1<<(edge+1)
        before=state.copy()
        for w in range(16):
            if bool(w&left)!=bool(w&right):
                state[w]=cosine*before[w]-1j*sine*before[w^left^right]
    weights=abs(state)**2
    assert abs(weights.sum()-1)<2e-14
    assert all(weight<1e-28 or w.bit_count()==initial.bit_count() for w,weight in enumerate(weights))
    return float(sum(weights[8:])) if member[3] else 0.0


def calculate():
    c=read("inputs.json")
    stock=read(c["stock"])["known_stock"]
    n=stock["N"]
    assert n==128 and stock["K"]==63
    d=(n-1).bit_length()
    old=read(c["area"])
    b=float(Fraction(old["leg_choice_accept"]))
    gap=old["gap_KG"]
    full_time=read(c["physical_swap_clock"])["detuned"]["pi_over_2g_optional_1863_geom_time"]
    h=c["pulse_angle_error"]
    routes={}
    for key in ["route_A","route_B"]:
        route=c[key]
        prefixes=[rank([v^route[0] for v in route[1:j+1]]) for j in range(1,4)]
        passes=[(2**(d-r)-1)/(n-1) for r in prefixes]
        members=[tuple((((x^route[0])&a).bit_count()%2)==0 for x in route) for a in range(1,n)]
        assert all(abs(sum(all(row[:j+1]) for row in members)/(n-1)-passes[j-1])<1e-14 for j in range(1,4))
        times={}
        for t in c["time_points_in_full_exchange_units"]:
            gain=math.prod(math.sin(math.pi*max(0,min(1,t-j))/2)**2 for j in range(3))
            expected=b*passes[-1]*gain
            off=b*sum(area_click(m,t,False) for m in members)/(n-1)
            on=b*sum(area_click(m,t,True) for m in members)/(n-1)
            assert abs(off-on-expected)<3e-14
            times[str(t)]={"proper_time":t*full_time,"P_six_signal_off":off,"P_six_signal_on":on,
                           "lost_area_growth_in_a":2*expected,"lost_energy_receipt_KG":gap*expected}
        background=b*sum(row[-1] for row in members)/(n-1)
        bad=3*c["error_probability_per_guarded_edge"]+c["error_probability_of_terminal_read"]
        end_bounds=[background-b*passes[-1]-bad, background-b*passes[-1]*math.cos(h)**6+bad]
        routes[key]={"ranks":prefixes,"path_pass_conditional_start_hole":passes,
                     "last_pass_given_first_two":passes[-1]/passes[-2],"stopwatch":times,
                     "endpoint_six_with_control_and_readout_errors":end_bounds}
    A,B=routes["route_A"],routes["route_B"]
    pA=A["endpoint_six_with_control_and_readout_errors"][1]
    pB=B["endpoint_six_with_control_and_readout_errors"][0]
    trials=c["registered_ready_trials"]
    threshold=(pA+pB)/2
    classify=math.ceil(trials*threshold)
    def binomial(k,p):
        return math.exp(math.lgamma(trials+1)-math.lgamma(k+1)-math.lgamma(trials-k+1)+
                        k*math.log(p)+(trials-k)*math.log1p(-p))
    err=[sum(binomial(i,pA) for i in range(classify,trials+1)),
         sum(binomial(i,pB) for i in range(classify))]
    assert max(err)<.01
    return {"same_global_stationary_six":old["sparse_with_physical_guard"]["stationary_six"],
            "readout":{"valid_leg_choice":b,"full_edge_clock":full_time,
                       "raw_original_hole_at_source_per_ready_1876":1/n,
                       "mean_prepared_stocks_per_endpoint_accepted_group":n*trials},
            "routes":routes,"decision":{"qualified_trials":trials,"choose_B_at_or_above_six_count":classify,
            "upper_independent_error_probabilities_for_A_B":err,
            "unconditioned_ideal_endpoint_contrast_per_1876_stock":b*(A["path_pass_conditional_start_hole"][-1]-
                B["path_pass_conditional_start_hole"][-1])/n}}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    if isinstance(x,float):
        return float(f"{x:.12g}")
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=rounded(calculate())
    contents=json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    if args.check:
        assert result==read("results.json"),"stored results differ"
    else:
        (HERE/"results.json").write_text(contents,encoding="utf-8")
    print("1878 verified",hashlib.sha256(contents.encode()).hexdigest()[:12])
