"""Finite physical SWAP, generic controlled return, error budgets and timing."""
import argparse
import cmath
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def dag(a):
    return [list(map(complex.conjugate,col)) for col in zip(*a)]


def mul(a,b):
    return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]


def kron(a,b):
    return [[x*y for x in r for y in s] for r in a for s in b]


def trace(a):
    return sum(row[j] for j,row in enumerate(a))


def rotate(theta,phase):
    c,s = math.cos(theta),math.sin(theta)
    v = cmath.rect(s,phase)
    return [[c+0j,-v.conjugate()],[v,c+0j]]


def direct_test():
    # Mixed and misaligned: neither branch need preserve the prepared state.
    ident=[[1+0j,0j],[0j,1+0j]]
    rho=[[.8+0j,0j],[0j,.2+0j]]
    swap=[[complex(i==2*(j%2)+j//2) for j in range(4)] for i in range(4)]
    worst=0
    mismatch=0
    for j in range(1,26):
        u0=rotate(.053*j,.17*j)
        u1=rotate(.081*j,-.23*j)
        z=trace(mul(rho,mul(dag(u0),u1)))
        matched=mul(mul(u0,rho),dag(u0))
        initial=kron(rho,matched)
        k0=kron(u0,ident)
        k1=kron(u1,ident)
        r0=mul(mul(dag(k0),swap),k0)
        r1=mul(mul(dag(k1),swap),k1)
        effect=mul(dag(r0),r1)
        raw=trace(mul(initial,effect))
        worst=max(worst,abs(raw-abs(z)**2))
        mismatch=max(mismatch,abs(trace(mul(kron(rho,rho),effect))-abs(z)**2))
    assert worst<1e-12 and mismatch>.1
    return worst,mismatch


def calc(d):
    m=read("../3776/inputs.json")
    split=read("../3771/inputs.json")
    rate=read("../3771/results.json")["one_way_probability_with_registered_errors"][0]
    total_ns=d["out_ns"]+d["back_ns"]+d["physical_swap_slot_ns"]+d["analysis_latch_ns"]
    x=d["stroke_m"]
    hold_ns=split["hold_s"]*1e9
    motions={}
    for name in ("out_ns","back_ns"):
        t=d[name]*1e-9
        v=math.pi*x/(2*t)
        a=math.pi**2*x/(2*t*t)
        assert v<m["actual_speed_limit_m_s"] and a<m["actual_acceleration_limit_m_s2"]
        motions[name]=[v,a]
    tmin=max(math.pi*x/(2*m["actual_speed_limit_m_s"]),math.pi*math.sqrt(x/(2*m["actual_acceleration_limit_m_s2"])))
    fast_bound=read("../3776/results.json")["certified_sufficient_work_time_floor_ns"]
    assert total_ns <= hold_ns and d["out_ns"]>=fast_bound
    base_err=d["bounded_signed_statistical_halfwidth"]+d["bounded_signed_readout_halfwidth"]+2*split["spurious_split_assignment_fraction_of_split_flags_max"]
    residual=d["additional_common_channel_absolute_error"]
    den_err=base_err+2*d["return_operator_error_per_branch"]+residual
    num_err=den_err+2*d["swap_operator_error_per_branch"]+2*d["thermal_copy_trace_distance"]
    odpr=math.sqrt(2)*base_err+residual
    rb=d["example_round_reference_signed"]
    ob=d["example_open_reference_modulus"]
    cases=[]
    for c in d["example_open_work_visibility"]:
        swap=rb*c**2
        sqlo=max(0.,(swap-num_err)/(rb+den_err))
        sqhi=min(1.,(swap+num_err)/(rb-den_err))
        visibility=[math.sqrt(sqlo),math.sqrt(sqhi)]
        open_interval=[max(0.,ob-odpr)*visibility[0],min(1.,ob+odpr)*visibility[1]]
        cases.append({"work_visibility":c,"round_without_swap":rb,"round_with_swap":swap,
                      "inferred_abs_trace_interval":visibility,"predicted_open_radius":ob*c,
                      "predicted_open_radius_band":open_interval,
                      "predicted_open_Mermin_band":[4*p for p in open_interval]})
    complex_error,unmatched=direct_test()
    assert cases[0]["predicted_open_radius_band"][0]>1/math.sqrt(2)
    assert cases[1]["predicted_open_radius_band"][1]<1/math.sqrt(2)
    k=d["signed_components_including_open_holdout"]
    n=math.ceil(2*math.log(4*k/d["family_error"])/d["bounded_signed_statistical_halfwidth"]**2)
    needed=k*n
    logr=math.log(2/d["family_error"])
    mu=needed+logr+math.sqrt(logr**2+2*needed*logr)
    h_eff=read("../3779/inputs.json")["true_sector_herald_efficiency_design_min"]
    return {"checked_25_noncommuting_thermal_return_errors_max":round(complex_error,12),
            "incorrectly_using_same_input_Gibbs_as_spare_max_abs_error":unmatched,
            "time_ns":total_ns,"open_holdout_elapsed_ns":total_ns-d["back_ns"],
            "motion_v_m_s_and_a_m_s2":motions,"shortest_return_allowed_ns":tmin*1e9,
            "total_ns_needed_for_140ns_out_and_fastest_return":d["alternative_out_ns"]+tmin*1e9+d["physical_swap_slot_ns"]+d["analysis_latch_ns"],
            "per_pair_exchange_Hamiltonian_spectral_span_over_h_MHz":500/d["physical_swap_slot_ns"],
            "all_heralds_component_measurement_error":base_err,
            "without_swap_signed_error":den_err,"with_swap_signed_error":num_err,
            "open_reference_radius_error":odpr,"flags_per_signed_component":n,
            "total_flags":needed,"source_trigger_cap_with_registered_herald_efficiency":math.ceil(mu/(rate*h_eff)),
            "cases":cases}


def tidy(val):
    if isinstance(val,dict):return {k:tidy(v) for k,v in val.items()}
    if isinstance(val,list):return [tidy(v) for v in val]
    return float(format(val,".10g")) if isinstance(val,float) else val


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    values=tidy(calc(read("inputs.json")))
    if args.check:
        assert values==read("results.json")
        print("3783: physical thermal SWAP, finite exposure and open-leg witness checked")
    else:
        with (HERE/"results.json").open("x",encoding="utf-8") as out:
            out.write(json.dumps(values,indent=2,allow_nan=False)+"\n")
