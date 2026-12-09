"""Published numerical moment holdouts and the full common-circular-cutoff alternative."""
import argparse
import cmath
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def flux_test(row, theoretical):
    (m0,e0),(m1,e1),(m2,e2) = [(F(str(y)),F(str(e))) for y,e in row]
    predicted = 2*m1 - m0 + theoretical
    error = e0 + 2*e1 + e2
    difference = m2 - predicted
    return dict(predicted_third=float(predicted), prediction_halfwidth=float(e0+2*e1),
                observed_third=float(m2), observed_second_difference=float(m2-2*m1+m0),
                predicted_second_difference=float(theoretical), difference=float(difference),
                error_box_halfwidth=float(error),
                minimum_extra_width_each=float(max(0,abs(difference)-error)/4),
                no_migrating_orbit_prediction=float(2*m1-m0-F(1,3)))


def cone_moments(n):
    t=cmath.exp(2j*math.pi/3)
    z=1-t
    moment=sum((-3)**j*math.comb(n,j)*((j+1)/z**(j+2)-(2*n+1)/z**(j+1))
               for j in range(n+1))
    return [2/3*(moment*t**(-a)).real for a in range(3)]


# Decimal real pairs suffice for the short finite polynomials in the sharp-aperture bound.
def cmul(v,w):
    a,b=v; c,d=w
    return (a*c-b*d,a*d+b*c)


def cadd(v,w):
    return (v[0]+w[0],v[1]+w[1])


def scale(v,x):
    return (v[0]*x,v[1]*x)


def finite_difference_2(x,root3):
    # A = 3/2 - i sqrt(3)/2; 1/A = 1/2 + i sqrt(3)/6.
    y=root3*x/2
    wave=(D(1),D(0)); term=wave
    for k in range(1,201):
        term=scale(cmul(term,(0,y)),D(1)/k)
        wave=cadd(wave,term)
    wave=scale(wave,(-3*x/2).exp())
    ax=(3*x/2,-y)
    inv=(D(".5"),root3/6)
    invpower=(D(1),D(0)); at=(D(1),D(0)); series=at
    g=[]
    for k in range(4):
        if k:
            at=scale(cmul(at,ax),D(1)/k)
            series=cadd(series,at)
        iv=cadd((D(1),D(0)),scale(cmul(wave,series),-1))
        invpower=cmul(invpower,inv)
        g.append(scale(cmul(invpower,iv),math.factorial(k)))
    moment=(D(0),D(0))
    for j in range(3):
        coeff=D((-3)**j*math.comb(2,j))/math.factorial(j)
        moment=cadd(moment,scale(cadd(g[j+1],scale(g[j],-5)),coeff))
    return D(2)/3*cmul((D("1.5"),3*root3/2),moment)[0]


def aperture(cfg,rowdata):
    with localcontext() as ctx:
        ctx.prec=75
        root3=D(3).sqrt()
        pi=D("3.141592653589793238462643383279502884197169399375105820974944592307816406")
        xmax=D(cfg["tail_split_x"])
        special=[D(0),xmax,D(5),(2-D(2).sqrt())/3,(2+D(2).sqrt())/3]
        k=0
        while True:
            x=(pi/3+2*pi*k)/root3
            if x>xmax: break
            special.append(x)
            k+=1
        vals=[(finite_difference_2(x,root3),x) for x in special]
        peak,location=max(vals)
        # Beyond x=18, |D'| <= 10 x^3 e^(-3x/2).
        decay=D("1.5")
        tail=10*(-decay*xmax).exp()*sum(
            D(math.factorial(3))/math.factorial(3-j)*xmax**(3-j)/decay**(j+1) for j in range(4))
        upper=max(peak,D(8)/3+tail)+D(str(cfg["absolute_numeric_padding"]))
    lower_measured=rowdata["observed_second_difference"]-rowdata["error_box_halfwidth"]
    return dict(stationary_points_and_endpoints=[[float(x),float(v)] for v,x in sorted(vals,key=lambda p:p[1])],
                max_on_first_interval=float(peak), peak_x=float(location),
                peak_R_over_lB=math.sqrt(2*float(location)), tail_absolute_bound=float(tail),
                upper_for_all_radii=float(upper), measured_lower=lower_measured,
                minimum_separation=lower_measured-float(upper))


def main(cfg):
    assert cfg["cone_order"]==3 and cfg["calibration_flux"]==[0,1] and cfg["holdout_flux"]==2
    rows={}
    for n,theory in [(1,-F(4,3)),(2,F(8,3))]:
        ideal=cone_moments(n)
        assert abs(ideal[2]-2*ideal[1]+ideal[0]-float(theory))<2e-13
        rows[str(n)]=flux_test(cfg["shifted_moments_thesis"][str(n)],theory)
        rows[str(n)]["ideal_infinite_moments"]=ideal
    radius=aperture(cfg,rows["2"])
    assert radius["minimum_separation"] > .151
    assert rows["1"]["minimum_extra_width_each"]==0 and rows["2"]["minimum_extra_width_each"]>.039
    probe={}
    for name,data in cfg["thesis_prose"].items():
        vals=[]
        for n in [1,2]:
            v0,e0=data[0]; vn,en=data[n]
            pred=v0+(0 if name=="central_charge" else n)
            vals.append(dict(level=n,prediction=pred,observed=vn,
                             residual=vn-pred, interval_halfwidth=en+e0))
        probe[name]=vals
    return dict(third_flux_tests=rows, common_circular_aperture=radius, independent_level_predictions=probe)


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x: compare(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y): compare(a,b)
    else:
        assert math.isclose(x,y,abs_tol=2e-13,rel_tol=2e-12),(x,y)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    args=p.add_mutually_exclusive_group(required=True)
    args.add_argument("--write",action="store_true")
    args.add_argument("--check",action="store_true")
    opt=p.parse_args()
    r=main(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    path=HERE/"results.json"
    if opt.write: path.write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
    else:
        compare(r,json.loads(path.read_text(encoding="utf-8")))
        print("2965 exact cone holdout, level transport, all circular apertures verified")
