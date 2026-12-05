"""Operate the old birth gate and clock fixture on a sealed finite inventory."""
from argparse import ArgumentParser
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json
import math
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
OUT = HERE / "results.json"
SPEC = json.loads((HERE / "inputs.json").read_bytes())


def old(name):
    return json.loads((STAGE / name).read_bytes(), parse_float=D)


def dec(x):
    return D(x.numerator)/D(x.denominator)


def menu(n, p):
    mean = n*p
    low = math.floor(mean)
    extra = mean-low
    return [(low,1-extra)] + ([(low+1,extra)] if extra else [])


def schedule(ex, kraus, completion):
    n = ex["n"]
    p = F(*ex["p"])
    b = ex["shift_bits"]
    c = ex["count_bits"]
    cap = SPEC["return_cap"]
    total_weight = F(0)
    margins = [F(0)]*n
    counts = {}
    for bits in product(range(2),repeat=b+c):
        k = math.floor(n*p) + (bits[0] if c else 0)
        shift = int("".join(str(t) for t in bits[c:]),2)
        one = F(1,2**len(bits))
        counts[k] = counts.get(k,F(0))+one
        chosen = {(shift+j)%n for j in range(k)}
        underlying = np.eye(2)
        for bit in bits:
            underlying = kraus[bit] @ underlying
        np.testing.assert_allclose(underlying.conj().T @ underlying,float(one)*np.eye(2),atol=2e-12)
        # Compare original instrument's finite symmetric repair in each branch.
        repair = completion(sum(bits)%2,cap,True)
        assert repair == 1-F(1,2**cap)
        total_weight += one * repair
        for j in chosen:
            margins[j] += one * repair
    assert counts==dict(menu(n,p)) and all(w/total_weight==p for w in margins)
    return {"bits_before_repair":b+c, "max_blanks_birth_slots":b+c+cap,
            "conditional_early_probability_every_address":str(p),
            "receipt_and_return_probability":str(total_weight),
            "limited_mean_births":float(b+c+2*(1-F(1,2**cap))),
            "counts":{str(k):str(v) for k,v in counts.items()}}


def evaluate():
    seed = runpy.run_path(str(STAGE / "../archive_1818_1854/1824/check.py"))
    _, kraus = seed["original"]()
    old_geom = runpy.run_path(str(STAGE / "1860/check.py"))
    fixture = old("1859/inputs.json")
    clocks = old("1860/inputs.json")
    result = old("1860/results.json")
    e = result["active_payment"]["inner_local"]
    a = fixture["radii"]["inner"]
    b = fixture["radii"]["outer"]
    r = fixture["radii"]["midpoint_clock"]
    mu0 = fixture["new_static_fixture"]["inner_proper_mass_length_base"]
    duration = clocks["source_clock_duration"]
    z0 = (mu0+e)/a
    def profile(t):
        f = 6*t*t-8*t**3+3*t**4
        l = 4*t**3-3*t**4
        df = 12*t*(1-t)**2
        dl = 12*t*t*(1-t)
        for flag, expected in [(True,(f,df)),(False,(l,dl))]:
            np.testing.assert_allclose(old_geom["cumulative_and_density"](flag,float(t)),list(map(float,expected)),atol=2e-14)
        return f,l,df,dl

    def read(share, t, radius):
        f,l,df,dl = profile(t)
        fraction = l+share*(f-l)
        z = z0-e/a*fraction
        q = a/radius
        lapse = q+(1-q)/(1-z)**2
        fr = 1-q+q*(1-z)**2
        initial = 1-q+q*(1-z0)**2
        energy_per_payment = radius*(fr.sqrt()-initial.sqrt())
        source_rate = e/duration*(dl + share*(df-dl))
        return lapse,energy_per_payment,source_rate/lapse

    def at(v, t, radius, score):
        return read(dec(v),t,radius)[score]

    all_results = {}
    for ex in SPEC["examples"]:
        n=ex["n"]
        p=F(*ex["p"])
        mu=n*p
        lo=math.floor(mu)
        hi=math.ceil(mu)
        active=menu(n,p)
        sampler=schedule(ex,kraus,seed["completion"])
        for t in [D("0.1"),D("0.5"),D("0.9")]:
            for rad in [r,b]:
                vals=[read(D(k)/n,t,rad) for k in range(n+1)]
                intended=read(dec(p),t,rad)
                for axis in (0,1):
                    lower=sum(dec(w)*vals[k][axis] for k,w in active)
                    upper=(1-dec(p))*vals[0][axis]+dec(p)*vals[n][axis]
                    # Every extreme distribution with the stated mean has <=2 atoms.
                    for i in range(lo+1):
                        for j in range(hi,n+1):
                            if i==j:
                                middle=vals[i][axis]
                            else:
                                alpha=dec((mu-i)/(j-i))
                                middle=(1-alpha)*vals[i][axis]+alpha*vals[j][axis]
                            assert lower-D("1e-50")<=middle<=upper+D("1e-50")
                    if lo==hi:
                        assert abs(lower-intended[axis])<D("1e-50")
                if lo==hi:
                    assert vals[lo]==intended
        t=D(".5")
        refs=read(dec(p),t,r)
        metrics={}
        for label,distribution in (("balanced",active),("all_shared",[(0,1-p),(n,p)])):
            actual=[sum(dec(w)*at(F(k,n),t,r,index) for k,w in distribution) for index in range(2)]
            metrics[label]={"clock_jensen":float(actual[0]-refs[0]),
                           "local_fluence_jensen_per_payment":float(actual[1]-refs[1])}
        all_results[str(n)]={"p":str(p),"sampler":sampler,
            "midpoint_target_clock_fluence_per_payment_and_received_power":list(map(float,refs)),
            "midpoint_excess":metrics}
    p=D(3)/8
    expected=read(p,D(".5"),r)[0]
    separation=min(abs(read(v,D(".5"),r)[0]-expected) for v in (D(0),D(1)))
    curve_slope=2*(1-a/r)/(1-z0)**3*(e/a)*D(16)/9
    budget=2*(clocks["single_squared_arrival_rate_error"]+
             curve_slope*D(str(SPEC["normalized_marker_halfwidth"])))
    threshold=D(str(SPEC["normalized_timing_test_threshold"]))
    assert budget < threshold < separation-budget
    power_cap=e/duration*D(16)/9
    assert power_cap<result["bounded_support"]["certified_cap_at_least_over_whole_interval"]
    return {"examples":all_results,"verified_before_emission":"conditioned on enough paid cells; independent stock wait is an illustration",
            "squared_clock_finite_test_N8":{"per_curve_slope_upper":float(curve_slope),
            "two_curve_total_budget":float(budget),"sharp_center_min_separation":float(separation),
            "threshold":float(threshold)},"uniform_power_peak_upper":float(power_cap),
            "common_certified_support_capacity_lower":float(result["bounded_support"]["certified_cap_at_least_over_whole_interval"])}


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    with localcontext() as ctx:
        ctx.prec=62
        data=evaluate()
    if parser.parse_args().check:
        if data!=json.loads(OUT.read_bytes()):
            raise SystemExit("1864 main result mismatch")
    else:
        with OUT.open("x",encoding="utf-8",newline="\n") as stream:
            stream.write(json.dumps(data,indent=2)+"\n")
    print("1864 main PASS",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])

