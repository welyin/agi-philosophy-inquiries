"""Independent positive-kernel ratio and ensemble calorimetric contrast for a floating island."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def ratio(y):
    return ((y+36)*(y*y+18*y+144))/(2*(y+9)*(y*y+42*y+576))


def bisect(lo,hi):
    def f(y):
        return ((y-126)*y-1440)*y+15552
    for _ in range(60):
        mid=(lo+hi)/2
        if f(lo)*f(mid)<=0:
            hi=mid
        else:
            lo=mid
    return (lo+hi)/2


def charge_power(n, temp, ec_K, const, nodes):
    # One-reservoir integral using ordinary frequency, power in fW.
    h,k=const["h"],const["k"]
    t=temp*1e-3
    hertz=k*t/h
    u,weights=np.polynomial.legendre.leggauss(nodes)
    freq=28*(1+u)*hertz
    transmission=(2*np.pi*freq)**2/((2*np.pi*freq)**2+(2*n*k*ec_K/h)**2)
    integrand=h*freq/np.expm1(freq/hertz)*transmission
    return float(28*hertz*1e15*(weights@integrand))


def run(cfg):
    hot,cold=50.,cfg["sources"]["floating"]["reference_bath_mK"]
    ec=cfg["sources"]["floating"]["Coulomb_diamond_Ec_over_kB_K_approx"]
    def extra(nodes):
        def one(n):
            return (charge_power(n,hot,ec,cfg["constants"],nodes)
                    -charge_power(n,cold,ec,cfg["constants"],nodes))
        return one(2)-one(4)
    excess=extra(96)
    assert abs(excess-extra(144))<1e-12 and .11231<excess<.11234
    y_min,y_max=bisect(6.,7.),bisect(135.,136.)
    rmin,rmax=ratio(y_min),ratio(y_max)
    assert rmin<.5<rmax<.505
    data=cfg["sources"]["incremental"]["filling4"]
    by_n=dict(zip(data["N"],data["alpha"]))
    a,b=-by_n[3],by_n[6]
    return {"matched_kernel_ratio_range":[rmin,rmax],"dimensionless_frequency_squared_at_extrema":[y_min,y_max],
            "matched_kernel_minimum_equal_absolute_halfwidth":(a-rmax*b)/(1+rmax),
            "matched_kernel_minimum_equal_relative_halfwidth":(a-rmax*b)/(a+rmax*b),
            "differential_heat_excess_fW_50mK":excess}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--write",action="store_true")
    choice.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=HERE/"independent_results.json"
    result=run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.write:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        saved=json.loads(out.read_bytes())
        assert result.keys()==saved.keys()
        assert all(np.allclose(v,saved[key],rtol=5e-11,atol=5e-13) for key,v in result.items())
        print("2960 independent absolute calorimetry and matched-window ratio checked.")
