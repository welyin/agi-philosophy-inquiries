"""Two-power calibration and holdouts for the Berkeley Rb effective model."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def survival(modes, a, eta, gamma, nb, dark, time):
    """All light-induced jumps occur; only registered jumps absorb a trajectory."""
    single = a / modes
    k = eta * single
    b = gamma + 2*k
    speed = math.hypot(b, math.sqrt(8*k*((1-eta)*single + gamma*nb)))
    positive = 2*((1-eta)*single + gamma*nb)/(b+speed)
    negative = -(b+speed)/(4*k)
    r = (nb-positive)/(nb-negative)
    log_mode = (math.log1p(-r) - k*(2*positive+1)*time
                - math.log1p(-r*math.exp(-speed*time)))
    return math.exp(modes*log_mode-dark*time)


def invert_eff(modes,a,g,n,d,t,target,box):
    lo, hi = box
    assert survival(modes,a,lo,g,n,d,t) >= target >= survival(modes,a,hi,g,n,d,t)
    for _ in range(54):
        mid = (lo+hi)/2
        if survival(modes,a,mid,g,n,d,t) > target:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def subdivisions(bounds, pieces):
    lo, hi = bounds
    return [(lo+(hi-lo)*i/pieces,lo+(hi-lo)*(i+1)/pieces) for i in range(pieces)]


def heat_factor(g,t):
    return 1 + math.expm1(-g*t)/(g*t)


def run():
    p=json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    rb=json.loads((HERE/p["thermal"]).read_text(encoding='utf8'))["values"]
    sp=json.loads((HERE/p["parent_power"]).read_text(encoding='utf8'))
    per_photon=sp["2012"]["site_count_cases"]["3"]["on_axis_point_site_power_interval_W"]
    a=[P*p["calibrated_photons_low"]/(rb["h_Js"]*rb["frequency_Hz"]) for P in per_photon]
    n=p["thermal_mode_n"]
    g=[x*math.tau for x in p["bath_Hz"]]
    dark=p["dark_count_rate_total_Hz"]
    e=p["counter_efficiency_prior"]
    tl,th=p["low_time_s"],p["high_time_s"]
    x=p["high_to_low_cavity_photon_ratio"]
    st=p["example_training_timeout_probability"]
    err=p["training_halfwidth"]
    mid=lambda pair: sum(pair)/2
    def predict(M):
        eff=invert_eff(M,mid(a),mid(g),mid(n),mid(dark),mid(tl),st,e)
        main=survival(M,mid(a)*mid(x),eff,mid(g),mid(n),mid(dark),mid(th))
        hold=[1.,0.]
        eff_bounds=[1.,0.]
        # Enclose the shared physical a, Gamma and nb cell by cell. Independent
        # timing errors and dark rates at the two settings take their extremes.
        for a0,a1 in subdivisions(a,8):
            for g0,g1 in subdivisions(g,4):
                for n0,n1 in subdivisions(n,4):
                    elo=invert_eff(M,a1,g0,n1,dark[1],tl[1],st+err,e)
                    ehi=invert_eff(M,a0,g1,n0,dark[0],tl[0],st-err,e)
                    qlo=survival(M,a1*x[1],ehi,g0,n1,dark[1],th[1])
                    qhi=survival(M,a0*x[0],elo,g1,n0,dark[0],th[0])
                    hold=[min(hold[0],qlo),max(hold[1],qhi)]
                    eff_bounds=[min(eff_bounds[0],elo),max(eff_bounds[1],ehi)]
        # A constructive pair inside the training box leads to the same holdout.
        if M==1:
            aa,gg,nn,dl,ttrain,pl,ht,xx=a[0],g[1],n[1],dark[1],tl[1],st+err,th[0],x[0]
        else:
            aa,gg,nn,dl,ttrain,pl,ht,xx=a[1],g[0],n[0],dark[0],tl[0],st-err,th[1],x[1]
        qe=invert_eff(M,aa,gg,nn,dl,ttrain,pl,e)
        target=.0555
        dh=math.log(survival(M,aa*xx,qe,gg,nn,0,ht)/target)/ht
        assert dark[0]<=dh<=dark[1]
        assert math.isclose(survival(M,aa*xx,qe,gg,nn,dh,ht),target,abs_tol=1e-14)
        witness={"a_low_Hz":aa,"gamma_over_2pi_Hz":gg/math.tau,
                 "thermal_n":nn,"dark_low_Hz":dl,"low_time_s":ttrain,
                 "actual_training_prob":pl,"efficiency":qe,"high_time_s":ht,
                 "high_to_low_drive":xx,"dark_high_Hz":dh,"actual_holdout_prob":target}
        return {"nominal_fitted_eta":eff,"nominal_unfitted_high_survival":main,
                "eta_outer_box":eff_bounds,"high_survival_outer_box":hold,"witness":witness}
    count={str(M):predict(M) for M in p["modal_models"]}

    # Monotone heat_factor; interval arithmetic retains all registered inputs.
    lo=2*a[0]/g[1]*(x[0]*heat_factor(g[0],th[0])-heat_factor(g[1],tl[1]))
    hi=2*a[1]/g[0]*(x[1]*heat_factor(g[1],th[1])-heat_factor(g[0],tl[0]))
    disjoint=lo-hi/2
    trials=math.ceil(math.log(4/p["overall_error_probability"])/(2*min(err,p["proposed_holdout_probability_error"])**2))
    return {"absolute_low_drive_a_per_s":a,"training_target_and_halfwidth":[st,err],
            "count_holdout":count,"both_settings_Hoeffding_preparations_each":trials,
            "days_two_settings_excluding_controls":[2*trials*t/86400 for t in p["preparation_seconds"]],
            "heterodyne_high_minus_low_sum_over_difference_outer_boxes":{"1":[lo,hi],"2":[lo/2,hi/2]},
            "heterodyne_gap_lower":disjoint,"maximum_common_error_halfwidth_each_model":disjoint/2,
            "minimum_expected_net_detected_photons_per_low_preparation_if_ideal_counter":e[0]*a[0]*tl[0]}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-11,abs_tol=1e-13), (a,b)


if __name__=="__main__":
    flags=argparse.ArgumentParser()
    flags.add_argument("--check",action="store_true")
    args=flags.parse_args()
    out=run()
    if args.check:
        compare(out,json.loads((HERE/"results.json").read_text(encoding="utf8")))
        assert out["heterodyne_gap_lower"]>1
        print("PASS 3723: withheld survival, non-identifiability at stated precision, gain-free spectrum")
    else:
        print(json.dumps(out,indent=2))
