"""All-shape finite-charge certificates for a carrier and neutral scalar in R^3."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def bounds(q, m, mediator_mass, v, steps):
    plateau = (mediator_mass*v)**2/2
    f0 = math.sqrt(plateau)/m
    radius = (math.sqrt(1+4*mediator_mass*math.sqrt(q/(2*v*v)))-1)/(2*mediator_mass)
    upper = math.pi*q/radius + 2*math.pi*v*v*radius*(1 + mediator_mass*radius
                                                     + (mediator_mass*radius)**2/3)
    leading = 4*math.pi/3*(4*plateau)**0.25*q**0.75
    best, best_level = 0., 0.
    for i in range(steps+1):
        level = f0*10**(-3+9*i/steps)
        w = plateau/(1+(f0/level)**2)
        prefactor = leading*(w/plateau)**0.25
        # The lower bound is valid for every positive cutoff, even off its optimum.
        def rhs(energy):
            return prefactor*max(0.,1-2*energy*level/(q*math.sqrt(w)))**0.75
        lo, hi = 0., prefactor
        for _ in range(58):
            mid = (lo+hi)/2
            if mid < rhs(mid):
                lo = mid
            else:
                hi = mid
        if lo > best:
            best, best_level = lo, level
    assert 0 < best < upper and 0 < best_level
    return {"lower":best, "upper":upper, "leading":leading, "trial_radius":radius,
            "cutoff":best_level, "lower_over_leading":best/leading, "upper_over_leading":upper/leading}


def compute(cfg):
    m, M, v = [cfg[k] for k in ("charged_mass","neutral_mass","vev")]
    rows=[]
    for q in cfg["charges"]:
        args=(m,M,v,cfg["cutoff_grid_steps"])
        one, two = bounds(q,*args), bounds(2*q,*args)
        interval=[two["lower"]/(2*one["upper"]),two["upper"]/(2*one["lower"])]
        rows.append({"Q":q,"certificate":one, "twice_Q":two,
                     "two_to_two_separated_ratio_bounds":interval,
                     "strict_fusion_energetically_allowed":interval[1]<1})
    assert rows[-1]["strict_fusion_energetically_allowed"]
    assert rows[-1]["certificate"]["lower_over_leading"]>.98
    return {"large_charge_coefficient":4*math.pi/3*(2*M*M*v*v)**0.25,
            "asymptotic_mass_ratio":2**-0.25, "rows":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=compute(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if parser.parse_args().check:
        saved=json.loads(path.read_bytes())
        # Compare dimensionful outputs at relative tolerance across math libraries.
        def validate(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a: validate(a[k],b[k])
            elif isinstance(a,list):
                assert len(a)==len(b)
                for x,y in zip(a,b): validate(x,y)
            elif type(a) is float:
                assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-13),(a,b)
            else:
                assert a==b,(a,b)
        validate(result,saved)
        print("3309 all-shape lower and upper bounds and two-charge brackets verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
