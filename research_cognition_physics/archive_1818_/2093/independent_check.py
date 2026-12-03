"""One-port finite spatial detection of a protected physical address."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from numpy.polynomial import Polynomial, Chebyshev

HERE=Path(__file__).resolve().parent

def evaluate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    assert cfg["hop"]==cfg["exchange"]==1 and cfg["gap"]==2.5
    n,d=8,64
    L=-4096
    width=math.pi/d
    kc=math.acos(1-cfg["read_center"]/2)
    lo,hi=kc-width/2,kc+width/2
    energy=lambda k: 2*(1-math.cos(k))
    a,b=energy(lo),energy(hi)
    gap=cfg["gap"]
    assert cfg["read_band"][0]<a<b<cfg["read_band"][1]
    def B(x):
        return math.sqrt(x*(4-x)*(x+gap)*(x+gap-4))
    # The inverse reflection probability is a fourth-degree cosine polynomial.
    x=Polynomial([2.,-2.])
    inv=(1+x*(4-x)*(x+gap)*(x+gap-4)).convert(kind=Chebyshev)
    sinc=lambda z: 1 if z==0 else math.sin(z)/z
    harmonic=sum(v*math.cos(j*kc)*sinc(j*width/2) for j,v in enumerate(inv.coef))
    pr=1/harmonic
    prob=lambda shift: width/(2*math.pi)*sinc(width*shift/2)**2
    central=sum(prob(i) for i in range(-d,d))
    assert abs(prob(0)-1/(2*d))<1e-15
    assert max(prob(2*d*j) for j in range(1,n))<1e-28
    amp2=pr/(2*math.pi*width)
    b0,b1=B(a),B(b)
    variation=math.hypot(1,b0)+math.hypot(1,b1)+b1-b0
    length=2*d*n
    distance=abs(2*L+2*(n-1)*d+d)
    pin=length*amp2*(variation/distance)**2
    guard=2*math.sqrt(pr*pin)+pin
    clock_spread=0.05
    clock_trace=clock_spread*(b-a)/2
    # Day-zero tail budgets for finite preparation on a one-dimensional lead.
    T,H=10_000_000,5_000_000
    vmin=math.sqrt(a*(4-a))
    vmax=math.sqrt(b*(4-b))
    slope=T*vmin+L
    series=lambda f: (1/f**2+1/f)
    open2=8*amp2*series(slope)
    rho=2/(a+gap-2+math.sqrt((a+gap)*(a+gap-4)))
    closed2=amp2*(12/slope)**2*(1+rho**2)/(1-rho**2)
    qnorm=math.hypot(1,b1)+b1-b0
    tail2=8*amp2*qnorm*qnorm*series(H)
    prepare=math.sqrt(open2+closed2)+math.sqrt(tail2)
    assert prepare<0.004 and clock_trace<.0025
    err_other=.01
    mu=(2*central-1)*pr-2*guard-2*err_other
    M=2200
    risk=2*math.exp(-M*mu**2/2)
    assert risk < .01
    narrow=math.acos(1-cfg["read_band"][1]/2)-math.acos(1-cfg["read_band"][0]/2)
    short=cfg["spacing_sites"]
    assert short*narrow<math.pi/2
    return dict(addresses=n, spacing=d, clock_time=T, source_cut_margin=H,
                source_window=[math.floor(-L-T*vmax-H),math.ceil(-L-T*vmin+H)],
                source_cut_trace_error_upper=prepare, clock_trace_error_upper=clock_trace,
                read_kinetic_interval=[a,b], conditional_reflection=pr,
                point_at_true_center_given_reflection=prob(0),
                true_spatial_bin_given_reflection=central,
                all_incident_neutral_port_probability_upper=pin,
                finite_detector_probability_correction_upper=guard, other_error_budget=err_other,
                true_bin_minus_all_others_lower=mu, packets_per_reader=M,
                two_readers_any_error_upper_given_cleared=risk,
                sufficient_additive_failure_budget_per_arrival_for_one_percent=(.01-risk)/(2*M),
                site_interval=[L-d,L+(2*(n-1)+1)*d-1],
                time_allowance_for_clock_in_hbar_over_J=clock_spread,
                smallest_unambiguous_centerclick_per_admitted_separated=pr/(2*d),
                narrow_d7_overlap_lower=math.cos(short*narrow),
                narrow_d7_error_lower_one_reflected=(1-math.sin(short*narrow))/2)

def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):return [clean(v) for v in x]
    if isinstance(x,float):return float(format(x,'.10g'))
    return x

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    arg=ap.parse_args(); out=clean(evaluate())
    raw=(json.dumps(out,sort_keys=True,indent=2)+"\n").encode()
    dest=HERE/"independent_results.json"
    if arg.check:
        assert json.loads(dest.read_bytes())==out
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
