"""Constant-field induced curvature from the enclosed areas of closed lattice walks."""
import argparse
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AXES = "txyz"


def bounds(num, den, R):
    x = Fraction(2*sum(num),den)**2
    return x**(R+1)*((R+1)/(1-x)+x/(1-x)**2)/24


def rational_faces(nums, den, degree):
    choose = [[math.comb(2*n,2*j) for j in range(n+1)] for n in range(degree+1)]
    out={}
    for i,j in combinations(range(4),2):
        polys=[[math.comb(2*n,n)*a**(2*n)*(n if b in (i,j) else 1)
                for n in range(degree+1)] for b,a in enumerate(nums)]
        row=polys[0]
        for poly in polys[1:]:
            row=[sum(choose[n][k]*row[k]*poly[n-k] for k in range(n+1))
                 for n in range(degree+1)]
        out[AXES[i]+AXES[j]]=sum((Fraction(row[n],6*n*den**(2*n))
                                   for n in range(2,degree+1)),Fraction(0))
    return out


def weighted_faces(nums, den, degree):
    # Merge axis groups with their binomial mixing probabilities to avoid overflow.
    r=np.arange(degree+1)
    logfact=np.array([math.lgamma(x+1) for x in range(2*degree+1)])
    bridge=np.exp(logfact[2*r]-2*logfact[r]-2*r*math.log(2))
    finals={}
    pairs=list(combinations(range(4),2))
    grouped=np.stack([(r if 0 in pair else 1)*bridge for pair in pairs])
    prev=nums[0]
    for b,freq in enumerate(nums[1:],1):
        p=prev/(prev+freq)
        other=np.stack([(r if b in pair else 1)*bridge for pair in pairs])
        nxt=np.zeros_like(grouped)
        for n in range(degree+1):
            k=r[:n+1]
            logp=(logfact[2*n]-logfact[2*k]-logfact[2*(n-k)]
                  +2*k*math.log(p)+2*(n-k)*math.log1p(-p))
            nxt[:,n]=np.sum(grouped[:,:n+1]*other[:,n::-1]*np.exp(logp),axis=1)
        grouped=nxt
        prev+=freq
    for a,(i,j) in enumerate(pairs):
        terms=grouped[a,2:]*(2*sum(nums)/den)**(2*r[2:])/(6*r[2:])
        finals[AXES[i]+AXES[j]]=float(np.sum(terms))
    return finals


def ratio_stats(b,relative):
    return {"z_polarization_x_over_y_squared_speed":b["xz"]/b["yz"],
            "z_polarization_squared_ratio_over_matter":b["xz"]/b["yz"]/relative,
            "x_direction_y_over_z_squared_speed": b["xy"]*b["tz"]/(b["ty"]*b["xz"]),
            "y_direction_x_over_z_squared_speed": b["xy"]*b["tz"]/(b["tx"]*b["yz"]),
            "axis_x_squared_speeds_by_y_z": [b["xy"]/b["ty"],b["xz"]/b["tz"]]}


def run():
    cases={}
    for label,nums,den,degree,exact in (("light",[127,135,120,110],1000,1152,False),
                                        ("rational_certificate",[8,14,9,5],100,64,True)):
        tail=bounds(nums,den,degree)
        beta=weighted_faces(nums,den,degree)
        out={"hoppings":[x/den for x in nums],"max_length":2*degree,
             "uniform_analytic_area_tail":float(tail),"curvatures":beta,
             "flat_matter_squared_speed_ratio_x_to_y":nums[1]/nums[2],
             **ratio_stats(beta,nums[1]/nums[2])}
        if exact:
            rat=rational_faces(nums,den,degree)
            assert max(abs(beta[k]-float(v)) for k,v in rat.items())<2e-16
            def enclosure(a,b,c,d):
                return [float(rat[a]*rat[b]/((rat[c]+tail)*(rat[d]+tail))),
                        float((rat[a]+tail)*(rat[b]+tail)/(rat[c]*rat[d]))]
            # Outward-rounded coarse intervals verified using rational arithmetic.
            lo=rat["xy"]*rat["tz"]/((rat["ty"]+tail)*(rat["xz"]+tail))
            hi=(rat["xy"]+tail)*(rat["tz"]+tail)/(rat["ty"]*rat["xz"])
            scale=10**9
            out["rigorous_x_direction_squared_polarization_ratio_interval"]=[
                math.floor(lo*scale)/scale, math.ceil(hi*scale)/scale]
            out["y_direction_roundoff_excluded_truncation_interval"]=enclosure("xy","tz","tx","yz")
            assert hi<1 or lo>1
        cases[label]=out
    return cases


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    vals=run()
    dest=HERE/"independent_results.json"
    def matches(a,b):
        if isinstance(a,dict):
            return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
        if isinstance(a,list):
            return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
        return math.isclose(a,b,rel_tol=2e-11,abs_tol=1e-27)
    if args.check:
        assert matches(vals,json.loads(dest.read_text(encoding="utf8")))
        print("3402 independent area sums OK")
    else:
        dest.write_text(json.dumps(vals,indent=2)+"\n",encoding="utf8")
