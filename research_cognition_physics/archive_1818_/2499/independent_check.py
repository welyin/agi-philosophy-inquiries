"""Passive null-field equality and a signed finite-wave-packet intervention."""
import argparse
import hashlib
import itertools
import json
from math import exp, expm1, isclose, log, pi, sinh
from pathlib import Path


HERE = Path(__file__).resolve().parent


def ray(u,k):
    return -expm1(-k*u)/k


def rate(u,k):
    return exp(-k*u)


def contractions(t1,t2,k):
    # W times (-4 pi); distinct times, cancelling the universal i0 convention.
    gap=t1-t2
    a=rate(t1,k)*rate(t2,k)/(ray(t1,k)-ray(t2,k))**2
    b=(k/(2*sinh(k*gap/2)))**2
    assert isclose(a,b,rel_tol=2e-14)
    return a,b


def integrate_plateau(k,a,width):
    # Independent midpoint quadrature of tagged response and pulse energy.
    steps=4000
    du=width/steps
    slope=total=0.
    for j in range(steps):
        pprime=rate(a+(j+.5)*du,k)
        slope+=pprime*du
        total+=pprime**2*du
    exact = ray(a+width,k)-ray(a,k)
    energy = exp(-2*k*a)*(-expm1(-2*k*width))/(2*k)
    assert isclose(slope,exact,rel_tol=2e-9) and isclose(total,energy,rel_tol=2e-9)
    return exact,energy


def compute():
    a,width,delta=.15,.2,.7
    rel=.02
    attempts=[]
    for k in (1.,2.):
        times=(.08,.28,.6,1.1)
        for t,s in itertools.combinations(times,2):
            contractions(t,s,k)
        raw0,raw1=0.,0.
        for pair in ((0,1,2,3),(0,2,1,3),(0,3,1,2)):
            x,y,z,w=(times[i] for i in pair)
            first=contractions(x,y,k)
            last=contractions(z,w,k)
            raw0+=first[0]*last[0]
            raw1+=first[1]*last[1]
        assert isclose(raw0,raw1,rel_tol=2e-14)
        first,efirst=integrate_plateau(k,a,width)
        second,esecond=integrate_plateau(k,a+delta,width)
        ratio=second/first
        assert isclose(ratio,exp(-k*delta))
        lo,hi=ratio*(1-rel)/(1+rel), ratio*(1+rel)/(1-rel)
        assert hi < (1-rel)/(1+rel)
        attempts.append({"kappa":k,"thermal_temperature":k/(2*pi),"one_chiral_steady_flux":k*k/(48*pi),
                         "two_integrated_signed_responses":[first,second],
                         "two_additional_outgoing_energies_density_unit_1":[efirst,esecond],
                         "energy_in_input_preimages":[first,second],
                         "ratio":ratio,"ratio_interval":[lo,hi],
                         "four_point_times":list(times),"four_point_times_16pi^2":raw0})
    return {"round":2499,"independent_scope":"free Gaussian outgoing chiral derivative on local interval",
            "response_start_width_spacing":[a,width,delta],"gain_tolerance_fraction":rel,
            "static_interval":[(1-rel)/(1+rel),(1+rel)/(1-rel)],"required_kappa_spacing":2*log((1+rel)/(1-rel)),
            "moving_distinct_pages":attempts,"static_thermal_tag_response_integrals":[width,width]}


def clean(value):
    if isinstance(value,float):
        return float(format(value,".10g"))
    if isinstance(value,list):
        return [clean(item) for item in value]
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    return value


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=(json.dumps(clean(compute()),indent=2,sort_keys=True)+"\n").encode()
    file=HERE/"independent_results.json"
    if args.check:
        if result!=file.read_bytes():
            raise SystemExit("2499 independent mismatch")
    else:
        file.write_bytes(result)
    print("2499 independent",hashlib.sha256(result).hexdigest()[:12])


if __name__=="__main__":
    main()
