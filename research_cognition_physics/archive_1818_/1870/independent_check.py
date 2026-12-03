"""Retarded reception on a fixed accelerated clock and finite-bath side records."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT/path).read_text(encoding="utf-8"))


def page(x0,d,s,t,speed):
    return x0+s*d+s*speed*(t-d)


def first_rapidity(radius,t,x):
    u,v=t-x,t+x
    if u>=0:
        return None
    return max(math.log(radius/(-u)),math.log(v/radius) if v>0 else -math.inf)


def signed_flux_deficit(prob,p,n):
    """Relative entropy of the partly fired bank to its own Gibbs input."""
    terms=[]
    for k in range(n+1):
        w=math.comb(n,k)*p**k*(1-p)**(n-k)
        z=prob*(k/(n*p)-1)
        terms.append(w*((1+z)*math.log1p(z)-z if z>-1 else 1.))
    return math.fsum(terms)


def conditional_deficit(gamma,real,false,p,n):
    a=real*gamma+false*(1-gamma)
    positive=a*signed_flux_deficit(real*gamma/a,p,n) if a else 0.
    negative=(1-a)*signed_flux_deficit((1-real)*gamma/(1-a),p,n) if a<1 else 0.
    return positive+negative


def compute():
    old=read("../1869/results.json")
    n=read("../1869/inputs.json")["base_size"]
    model=read("inputs.json")
    mass=read(model["mass_reference"])["receiver_rest_mass"]
    gap=read("../1866/results.json")["gap_KG"]
    p=old["p"]
    x0=model["emitter_position"]
    R=1/model["boost_normalization"]
    d=model["receiver_separation_from_emitter"]
    speed=gap/(mass+gap)
    gate,contact=1.25,1.30
    events={}
    for s in (-1,1):
        for t in (10.,11.):
            x=page(x0,d,s,t,speed)
            eta=first_rapidity(R,t,x)
            events[f"{s},{int(t)}"]={"x":x,"u":t-x,"v":t+x,"first_eta":eta,
                                    "first_proper_time":None if eta is None else R*eta}
            if eta is not None:
                assert R*math.sinh(eta)>=t
                assert math.isclose(R*math.sinh(eta)-t,R*math.cosh(eta)-x,abs_tol=1e-12)
    intervals={}
    for t0 in (10.,11.):
        vals,minus_u=[],[]
        for R1,t,d1,pos,dx,dv in itertools.product([9.98,10.02],[t0-.02,t0+.02],
                 [d-.01,d+.01],[x0-.01,x0+.01],[-.01,.01],[-.0005,.0005]):
            vals.append(first_rapidity(R1,t,page(pos,d1,1,t,speed+dv)+dx))
            minus_u.append(t-page(pos,d1,-1,t,speed+dv)-dx)
        assert min(minus_u)>0
        intervals[str(int(t0))]={"right_eta_range":[min(vals),max(vals)],"left_u_range":[min(minus_u),max(minus_u)]}
    assert intervals["10"]["right_eta_range"][1]<gate-.005
    assert intervals["11"]["right_eta_range"][0]>contact+.015
    tstar=(x0+d-speed*d-R*math.exp(-gate))/(1-speed)
    v_slack=R*math.exp(gate)-(tstar+page(x0,d,1,tstar,speed))
    full=signed_flux_deficit(1,p,n)
    beta_heat=old["beta_heat_per_fired"]
    D0={};q=.5
    for label in ("1/64","1/1024"):
        gamma=1/int(label.split("/")[1])
        blind=signed_flux_deficit(gamma,p,n)
        all_seen=gamma*full
        seen=q*all_seen+(1-q)*blind
        assert math.isclose(blind,old["examples"][label]["no_tag"]["deficit_nats"],abs_tol=1e-14)
        assert math.isclose(all_seen,old["examples"][label]["trigger_visible_address_hidden"]["deficit_nats"],abs_tol=1e-14)
        D0[label]={"conditional_mean_heat_KG":gamma*(1-p)*gap,"blind_nats":blind,"half_delivery_nats":seen,
                   "half_delivery_over_beta_Q":seen/(gamma*beta_heat),
                   "half_delivery_with_1pct_false_positive_over_beta_Q":
                       (q*conditional_deficit(gamma,1.,.01,p,n)+(1-q)*blind)/(gamma*beta_heat)}
    return {"M":mass,"photon_energy":gap,"recoil_speed":speed,"future_horizon_crossing_t":{
        str(s):(x0+s*d-s*speed*d)/(1-s*speed) for s in (-1,1)},"events":events,
        "bounded_calibration":intervals,"latest_right_lab_release_t_at_gate":tstar,"v_inequality_slack":v_slack,
        "right_doppler_d_observer_proper_time_over_emitter_proper_time_at_t10":
             R*(1-speed)/((page(x0,d,1,10,speed)-10)*math.sqrt(1-speed**2)),
        "rest_excitation_from_single_absorbed_ray":math.sqrt(mass**2+2*mass*gap)-mass,
        "beta_Q_per_fired":beta_heat,"same_heat_different_available_tags":D0,
        "asymptotic_half_delivery_over_beta_Q_exact_tags":q*full/beta_heat,
        "asymptotic_half_delivery_over_beta_Q_false_alarm_equal_gamma":
            q*2*signed_flux_deficit(.5,p,n)/beta_heat,
        "asymptotic_half_delivery_over_beta_Q_fixed_nonzero_false_alarm":0.}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    return float(f"{x:.10g}") if isinstance(x,(float,np.floating)) else x


if __name__=="__main__":
    pa=argparse.ArgumentParser()
    pa.add_argument("--check",action="store_true")
    arg=pa.parse_args()
    obj=clean(compute())
    data=(json.dumps(obj,indent=2,ensure_ascii=False)+"\n").encode()
    if arg.check:
        if read("independent_results.json")!=obj:
            raise SystemExit("recorded result differs")
    else:
        (ROOT/"independent_results.json").write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
