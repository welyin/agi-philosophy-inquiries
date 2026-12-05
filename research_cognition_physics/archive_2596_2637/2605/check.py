"""Directed flux-channel heat, charge and partition noise on the same chiral matter."""
import argparse
import hashlib
import json
from math import ceil, exp, expm1, log
from pathlib import Path


HERE = Path(__file__).resolve().parent


def branches(table):
    return {side:[(abs(y),m) for _,y,m in table if y*side>0] for side in (1,-1)}


def moment(branch, degree):
    return sum(m*q**degree for q,m in branch)


def excess(branch, x):
    # Units 2 q0**3 |V| Nflux tau(1-tau)/h.
    if x == 0:
        return moment(branch,4)
    return sum(m*q**3*(q*(1+2/expm1(q/x))-2*x) for q,m in branch)


def fermi(x):
    if x>=0:
        t=exp(-x)
        return t/(1+t)
    return 1/(1+exp(x))


def numerical_partition(q,x):
    # Integrate (f_L-f_R)^2 independently over E/(q0 |V|).
    n=4800
    low,high=-40*x,q+40*x
    step=(high-low)/n
    integral=0.
    for i in range(n+1):
        e=low+i*step
        weight=1 if i in (0,n) else 4 if i%2 else 2
        integral+=weight*(fermi((e-q)/x)-fermi(e/x))**2
    return integral*step/3


def four_thermal_settings(branch, hot, cold, tau_of_charge):
    # Integrals in q0 |V| energy units, output raw noise in 2 Nflux q0**2/h units.
    n=4800
    lim=40*hot
    step=2*lim/n
    sums=[0.,0.,0.,0.,0.]
    for i in range(n+1):
        e=-lim+i*step
        fh,fc=fermi(e/hot),fermi(e/cold)
        weight=1 if i in (0,n) else 4 if i%2 else 2
        sums[4]+=weight*(fh-fc)**2
        for q,m in branch:
            tau=tau_of_charge(q)
            for j,fill in enumerate((tau*fh+(1-tau)*fc,tau*fc+(1-tau)*fh,fh,fc)):
                sums[j]+=weight*m*q**3*fill*(1-fill)
    hc,ch,hh,cc,kernel=[v*step/3 for v in sums]
    measured=(hc+ch-hh-cc)/(2*kernel)
    exact=sum(m*q**3*tau_of_charge(q)*(1-tau_of_charge(q)) for q,m in branch)
    assert abs(exact-measured)<1e-8
    deficit=moment(branch,3)-4*exact
    return {"four_raw_hc_ch_hh_cc":[hc,ch,hh,cc],"thermal_kernel":kernel,
            "recovered_M":exact,"deficit":deficit}


def run(inp):
    sectors=branches(inp["weyl_table_one_family"])
    pos,neg=sectors[1],sectors[-1]
    summary={}
    for key,branch in (("A",pos),("B",neg)):
        summary[key]={"heat_channel_count":moment(branch,1),"electric_linear_weight":moment(branch,3),
                      "zero_T_partition_weight":moment(branch,4)}
    assert [moment(pos,k)-moment(neg,k) for k in (1,3,4)]==[0,0,420]
    temps={}
    transmission_error=inp["absolute_per_mode_transmission_error"]
    for x in inp["dimensionless_contact_temperatures"]:
        a,b=excess(pos,x),excess(neg,x)
        for branch in (pos,neg):
            numerical=sum(m*q**3*numerical_partition(q,x) for q,m in branch)
            assert abs(numerical-excess(branch,x))<1e-8
        bound=2*(moment(pos,4)+moment(neg,4))/expm1(1/x)
        assert abs(a-b-420)<=bound
        balanced_error=4*transmission_error**2*(a+b)
        temps[str(x)]={"A":a,"B":b,"directional_difference":a-b,"finite_T_bound_about_420":bound,
                      "partition_gain_absolute_difference_error_bound":balanced_error,
                      "difference_lower_after_both_budgets":420-bound-balanced_error}
    # In two flux quanta each charge has an even number of orbital lanes.
    # Route exactly half to each terminal without resolving internal colour.
    deterministic={}
    for side,branch in (("A",pos),("B",neg)):
        lane_counts=[(q, 2*q*m) for q,m in branch]
        assert all(count%2==0 for _,count in lane_counts)
        deterministic[side]={"transmitted_heat_per_flux":sum(n//2 for _,n in lane_counts)/2,
                            "transmitted_charge_weight_per_flux":sum(n//2*q*q for q,n in lane_counts)/2,
                            "partition_excess_noise":0}
    assert all(row["transmitted_heat_per_flux"]==9 and row["transmitted_charge_weight_per_flux"]==123
               for row in deterministic.values())
    three=[(3-2*mirrors)*420 for mirrors in range(4)]
    # Finite separately prepared zero-temperature wave packets, not sharp time slicing of a Fermi sea.
    K=inp["finite_packet_exposures_per_min_charge"]
    tau=inp["balanced_transmission"]
    assert tau==0.5
    charge_range=K*moment(pos,3)
    estimator_range=charge_range**2/(2*K*tau*(1-tau))
    epsilon=inp["finite_packet_error_per_direction"]
    alpha=inp["finite_packet_total_failure_probability"]
    pairs=ceil(estimator_range**2*log(4/alpha)/(2*epsilon**2))
    hot,cold = inp["thermal_swap_hot"],inp["thermal_swap_cold"]
    therm={}
    for side,branch in (("A",pos),("B",neg)):
        balanced=four_thermal_settings(branch,hot,cold,lambda q:0.5)
        imperfect=four_thermal_settings(branch,hot,cold,lambda q:0.5+0.01*(q-3))
        assert balanced["recovered_M"]==61.5
        therm[side]={"balanced":balanced,"unequal_example":imperfect}
    therm["two_direction_max_noise_error_from_registered_deficits"]=(
        2*max(q for q,m in pos+neg)*inp["thermal_swap_max_measured_deficit_per_direction"])
    return {"one_family":summary,"three_family_differences_by_number_mirrored":three,
            "four_thermal_contacts":therm,
            "direction_blind_zero_T_sum_one_family":moment(pos,4)+moment(neg,4),
            "finite_temperature":temps,"matched_mean_alternative_two_flux":deterministic,
            "independent_finite_packet_pairs_per_direction_sufficient":pairs,
            "individual_packet_estimator_range":estimator_range}


def canonical(x):
    if isinstance(x,dict):
        return {k:canonical(v) for k,v in x.items()}
    if isinstance(x,list):
        return [canonical(v) for v in x]
    return float(format(x,".12g")) if isinstance(x,float) else x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=canonical(run(json.loads((HERE/"inputs.json").read_text(encoding="utf8"))))
    encoded=json.dumps(result,indent=2,sort_keys=True)+"\n"
    out=HERE/"results.json"
    if args.check:
        if out.read_text(encoding="utf8")!=encoded:
            raise SystemExit("2605 primary recomputation differs")
    else:
        out.write_text(encoded,encoding="utf8")
    print("2605 primary",hashlib.sha256(encoded.encode()).hexdigest()[:12])
