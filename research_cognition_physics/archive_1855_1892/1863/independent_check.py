"""Finite clock windows, fixed payment inventory and source correlations."""
import argparse
from decimal import Decimal as D, localcontext
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
OUT = HERE / "independent_results.json"


def previous(name):
    return json.loads((STAGE / name).read_text(encoding="utf-8"), parse_float=D)


def compute():
    past = previous("1860/results.json")
    fixture = previous("1859/inputs.json")
    pulse = previous("1860/inputs.json")
    e = past["active_payment"]["inner_local"]
    a, r = [fixture["radii"][k] for k in ("inner", "midpoint_clock")]
    mass_floor = fixture["new_static_fixture"]["inner_proper_mass_length_base"]
    err = pulse["single_squared_arrival_rate_error"]
    A = 1 - a/r
    lo, span = mass_floor/a, e/a
    hi = lo + span
    def g(x):
        return 1-A + A/(1-x)**2
    def curv(x):
        return 6*A/(1-x)**4
    def residual(x, center):
        u = (x-center)/(1-center)
        return A/(1-center)**2*u*u*(3-2*u)/(1-u)**2
    def source_mass(k, n):
        return hi - span * D(k) / n

    def marginal(n, common):
        ks = (0,n) if common else range(n+1)
        weight = (lambda k: D(1)/2) if common else (lambda k: D(math.comb(n,k))/(2**n))
        center = (lo+hi)/2
        mean = sum(weight(k)*g(source_mass(k,n)) for k in ks)
        jensen = sum(weight(k)*residual(source_mass(k,n),center) for k in ks)
        var = span**2 / (4 if common else 4*n)
        lower = curv(lo)*var/2
        upper = curv(hi)*var/2
        assert lower <= jensen <= upper
        assert abs(mean-g(center)-jensen) < D("1e-40")
        std = sum(weight(k)*(g(source_mass(k,n))-mean)**2 for k in ks).sqrt()
        return [float(v) for v in (jensen,lower,upper,std)]
    # Old clocks, geometric energy conversion and the original certified wall capacities.
    assert abs(e - previous("1859/results.json")["source"]["single_X_energy"]
               *fixture["new_static_fixture"]["geometry_length_per_KG_energy"])<D("1e-14")
    cap = past["bounded_support"]["certified_cap_at_least_over_whole_interval"]
    peak = 3*D(".5").exp()*e/pulse["source_clock_duration"]
    assert peak < cap
    # Independent validation of the lapse from the Misner-Sharp mass, all finite N.
    for n in (1,8,64,256):
        aa, rr = n*a, n*r
        for k in range(n+1):
            mu = n*(mass_floor+e)-k*e
            m = mu - mu**2/(2*aa)
            assert abs(g(source_mass(k,n))-(1-2*m/rr)/(1-2*m/aa))<D("1e-40")

    n = 256
    middle = (g(lo)+g(hi))/2
    threshold = D("0.000002")
    advantage = (g(hi)-g(lo))/2 - 2*err - threshold
    core = max(abs(g(hi-span*t)-middle) for t in (D(1)/3,D(2)/3))
    assert core+2*err < threshold and advantage>0
    definite_count = sum(math.comb(n,k) for k in range(n+1)
                         if abs(g(source_mass(k,n))-middle)+2*err >= threshold)
    return {"names_for_moments":["jensen_gap","curvature_lower","curvature_upper","clock_rate_squared_sd"],
            "mid_window_clock_squared_at_endpoints": [float(g(lo)),float(g(hi))],
            "at_mean_source":float(g((lo+hi)/2)),
            "common_any_batch":marginal(1,True),
            "independent_by_size":{str(v):marginal(v,False) for v in (1,8,64,256)},
            "whole_batch_power_ceiling_bound_from_smooth_shape":float(peak),
            "old_certified_lower_power_capacity":float(cap),
            "finite_marker_test":{"size":n,"two_readings_error_bound":float(2*err),
                "threshold":float(threshold),"common_margin_after_errors":float(advantage),
                "independent_center_band_max_after_errors":float(core+2*err),
                "independent_hoeffding_false_positive_cap":2*math.exp(-n/18),
                "independent_exact_binomial_false_positive_cap":float(D(definite_count)/(2**n))}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    with localcontext() as ctx:
        ctx.prec=62
        answer=compute()
    if parser.parse_args().check:
        if answer != json.loads(OUT.read_bytes()):
            raise SystemExit("1863 independent result changed")
    else:
        with OUT.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(answer,indent=2)+"\n")
    print("1863 independent PASS",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])

