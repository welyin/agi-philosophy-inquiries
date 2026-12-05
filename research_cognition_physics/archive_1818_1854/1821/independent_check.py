"""Certify post-publication coherence using the original two-mode 65-site position instrument."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from math import factorial, isqrt
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
N = 65
GRID = 10**18
ORDER = 20


def atan_bracket(x, count):
    approx = sum((-1)**k*x**(2*k+1)/(2*k+1) for k in range(count))
    following = approx + (-1)**count*x**(2*count+1)/(2*count+1)
    return min(approx, following), max(approx, following)


def initial_wave():
    # The massless +velocity spin is fixed. Normalization 1/sqrt(4N) is kept outside.
    pi0 = F("3.1415926535897932384626433832795")
    a, b = atan_bracket(F(1,5), 26), atan_bracket(F(1,239), 8)
    assert pi0-F(1,10**30) < 16*a[0]-4*b[1] < 16*a[1]-4*b[0] < pi0+F(1,10**30)
    assert F(22,7)**55/factorial(55) < F(1,10**30)
    real, imag = [], []
    for site in range(N):
        x = 2*pi0*(site if site <= N//2 else site-N)/N
        c = sum((-1)**k*x**(2*k)/factorial(2*k) for k in range(28))
        s = sum((-1)**k*x**(2*k+1)/factorial(2*k+1) for k in range(27))
        real.append(GRID + round(GRID*c))
        imag.append(round(GRID*s))
    return real*2, imag*2


def step(state, d):
    real, imag = state
    out_r, out_i = [], []
    for g in range(2):
        start, other, z = g*N, (1-g)*N, 1-2*g
        for site in range(N):
            i = start+site
            def hop(a):
                value = 260*(a[start+(site-1)%N] - a[start+(site+1)%N])
                if site in (0,1):
                    value += 91*z*(2*site-1)*a[start+1-site]
                return value
            out_r.append(hop(real)-128*(imag[other+site]-d*z*imag[i]))
            out_i.append(hop(imag)+128*(real[other+site]-d*z*real[i]))
    return out_r, out_i


def evolved(seed, d):
    term = seed
    poly = seed
    denominator = GRID
    for k in range(1, ORDER+1):
        term = step(term, d)
        factor = k*1024  # 128 times the physical matrix, t=1/8
        denominator *= factor
        poly = [[factor*x+y for x,y in zip(p,q)] for p,q in zip(poly,term)]
    return poly, denominator


def outward(lo, hi, places=13):
    scale = 10**places
    def fmt(k):
        a,b = divmod(abs(k),scale)
        return ("-" if k<0 else "")+f"{a}.{b:0{places}d}"
    return [fmt((lo*scale).__floor__()), fmt((hi*scale).__ceil__())]


def calculate():
    spec = json.loads((HERE.parent/"1820/inputs.json").read_bytes())
    assert (spec["cycle_sites"], F(spec["spacing"]), F(spec["time"]), F(spec["bond_gain"])) == (N,F(16,65),F(1,8),F(7,20))
    seed = initial_wave()
    (ur, ui), den = evolved(seed,-1)
    (vr, vi), other_den = evolved(seed,1)
    assert den == other_den
    common = 4*N*den**2
    # Each exact state differs from the integer polynomial by less than eps.
    eps = F(3,GRID) + 2*F(7,8)**(ORDER+1)/factorial(ORDER+1)
    error = 2*eps+eps**2
    totals = [0,0,0]
    complex_sum = [0,0]
    for j in range(N):
        ids = (j,N+j)
        re = sum(vr[i]*ur[i]+vi[i]*ui[i] for i in ids)
        im = sum(vr[i]*ui[i]-vi[i]*ur[i] for i in ids)
        p = sum(ur[i]**2+ui[i]**2 for i in ids)
        q = sum(vr[i]**2+vi[i]**2 for i in ids)
        totals[0] += abs(re)
        totals[1] += isqrt(re**2+im**2)
        totals[2] += isqrt(p*q)
        complex_sum[0] += re
        complex_sum[1] += im
    # The sqrt integer floors cost no more than one numerator unit per site.
    vis = [(F(u,common)-error, F(u+N,common)+error) for u in totals]
    rad = isqrt(sum(x*x for x in complex_sum))
    forgotten = (F(rad,common)-error, F(rad+1,common)+error)
    rate = lambda x: F(1,2)+F(3,8)*x
    return_names = ["one_exchange_and_occupations","BA_Helstrom_with_site","BA_and_G_Helstrom_with_site"]
    assert vis[0][1] < vis[1][0] < vis[1][1] < vis[2][0] < vis[2][1] < 1
    # Match the original full spin simulation, which does not use these Fourier or integer sums.
    main = runpy.run_path(str(HERE.parent / "1820/check.py"))
    probe = main["prepare"]()
    u,v = [main["evaluate"](probe[d][2],.125) for d in (-1,1)]
    cross = (v.conj()*u).sum(axis=(0,1))
    a,b = (abs(u)**2).sum(axis=(0,1)), (abs(v)**2).sum(axis=(0,1))
    for ans, bound in zip([abs(cross.real).sum(),abs(cross).sum(),np.sqrt(a*b).sum()],vis):
        np.testing.assert_allclose(ans,float(bound[0]),atol=3e-15,rtol=0)
    return {"round":1821, "r":1, "p":0.25, "case":"opposite coherent exchange histories; equal priors",
            "success_before_position_ideal":0.875,
            "success_after_position":{name:outward(rate(x),rate(y)) for name,(x,y) in zip(return_names,vis)},
            "optimal_BA_success_if_position_discarded":outward(rate(forgotten[0]),rate(forgotten[1])),
            "visibility_factors":{name:outward(x,y) for name,(x,y) in zip(return_names,vis)},
            "wave_error_norm_upper":float(eps), "signed_thermal_energy_units":0.375}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    result=calculate()
    path=HERE/"independent_results.json"
    if args.check:
        if result!=json.loads(path.read_bytes()):
            raise SystemExit("Post-publication discrimination bounds differ")
        print("PASS 1821 independent",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
