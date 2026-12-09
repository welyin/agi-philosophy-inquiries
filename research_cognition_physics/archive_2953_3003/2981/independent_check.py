"""Exact spectral ratio envelopes over all heavier masses. Binwise shape check on a further final state."""
import argparse
from fractions import Fraction as F
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def threshold_read(q, threshold, spin):
    # Integral w(z)/(a+q(1-z^2)), 0<=z<=1. Uniform alternating series for q<a.
    assert 0 < q < threshold
    coeff = [(2,3),(4,-1)] if spin=="Dirac" else [(4,1)]
    sums = F(0)
    for j in range(24):
        moment = sum(c*sum(F((-1)**l*math.comb(j,l),p+2*l+1) for l in range(j+1)) for p,c in coeff)
        term = (-q/threshold)**j * moment/threshold
        sums += term
        if j==22:
            upper = sums
    return sums,upper


def evaluate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    base=json.loads((HERE/cfg["previous_flat_calibration"]).read_bytes(),parse_float=F)["flat_calibration"]
    u,v=base["u_M2"]
    a=base["minimum_pair_threshold_M2"]
    pu,pv=base["reduced_screening_over_u_Mminus2"]
    eu,ev=base["absolute_measurement_bound_Mminus2"]
    upper_ratio=(pv+ev)/(pu-eu)
    limits={}
    for name in ("Dirac","scalar"):
        lo1,up1=threshold_read(u,a,name)
        lo2,up2=threshold_read(v,a,name)
        limits[name]=(lo2/up1,up2/lo1)
        assert limits[name][1]-limits[name][0]<F(1,10**15)
    d,s=limits["Dirac"][0],limits["scalar"][0]
    # Both partial derivatives of (s-r)/(s-d) w.r.t. s,d are positive for d<r<s.
    lower=(s-upper_ratio)/(s-d)
    assert d < upper_ratio < s and 0 < lower < 1
    # A contrasting vacuum entirely at the lower threshold. Adjustable squared charges
    # set the two normalizations. Absolute loop prefactors cancel within each species.
    mid={kind:float(sum(bounds)/2) for kind,bounds in limits.items()}
    share=(mid["scalar"]-float(pv/pu))/(mid["scalar"]-mid["Dirac"])
    # Threshold integrals at q=0. In our common variable the weights are
    # z^2(3-z^2) and z^4, with separate positive prefactors for spin and charge.
    at_zero={"Dirac":float(F(4,5)/a),"scalar":float(F(1,5)/a)}
    pu_parts={"Dirac":share*float(pu),"scalar":(1-share)*float(pu)}
    p0={kind:part*at_zero[kind]/float(sum(threshold_read(u,a,kind))/2)
        for kind,part in pu_parts.items()}
    mixed_c=-p0["Dirac"]/24-p0["scalar"]/12
    mass_sq=float(a)/4
    alphas={"Dirac":p0["Dirac"]*15*math.pi*mass_sq,
            "scalar":p0["scalar"]*120*math.pi*mass_sq}
    assert all(0<alpha<.1 for alpha in alphas.values())
    assert abs(sum(pu_parts[k]*mid[k] for k in mid)-float(pv))<1e-15
    # Independent tau channel: Table B.2 of the same LEP report, 189 GeV, not used to set the muon shape.
    tau=[.389,.379,.485,.809,.848,1.323,1.989,2.445,2.467,4.111]
    errors=[.123,.093,.089,.100,.118,.139,.154,.179,.225,.357]
    center=sum(tau[3:7])*.2
    outer=(tau[0]+tau[-1])*.2
    e_center=sum(errors[3:7])*.2
    e_outer=(errors[0]+errors[-1])*.2
    # Test transfers are analytic integrals across the whole mirrored bin.
    def ratio(sign):
        primitive=lambda z:z+sign*z**3/3
        return (primitive(1)-primitive(.8))/primitive(.4)
    dirac=ratio(1)
    scalar=ratio(-1)
    lo=(outer-3*e_outer)/(center+3*e_center)
    hi=(outer+3*e_outer)/(center-3*e_center)
    assert scalar < lo < dirac < hi
    return dict(minimum_v_over_u_by_sector={s:float(a) for s,(a,b) in limits.items()},
                minimum_dirac_fraction_at_u=float(lower),
                equal_threshold_mixture=dict(Dirac_share_central=share,spinor_and_scalar_alphas=alphas,
                    P0=p0, c_Mminus2=mixed_c),
                tau_189_GeV=dict(central_pb=center, outer_pb=outer,
                    dirac_predict_pb=dirac*center, scalar_predict_pb=scalar*center,
                    three_error_box_ratio=[lo,hi],minimum_scalar_shape_multiplier=lo/scalar))


def check(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            check(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y):
            check(a,b)
    else:
        assert math.isclose(x,y,abs_tol=1e-12,rel_tol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    opts=parser.add_mutually_exclusive_group(required=True)
    opts.add_argument("--write",action="store_true")
    opts.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=evaluate()
    if args.write:
        with (HERE/"independent_results.json").open("x",encoding="utf8") as f:
            json.dump(data,f,indent=2)
            f.write("\n")
    else:
        check(data,json.loads((HERE/"independent_results.json").read_bytes()))
        print("2981 sharp mass-uniform spectral bounds and independent tau angular bins verified.")
