"""Exact spherical shell clock and charged-energy test, including scale and error."""
import argparse
from fractions import Fraction as F
from itertools import product
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
SET = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
OLD = json.loads((HERE/SET["source"]).read_text(encoding="utf-8"))
SITES = [[F(x) for x in band] for band in SET["clock_sites_in_units_of_a"]]
RADII = list(map(F,SET["radius_fractions"]))
H = F(SET["h"])
LAMBDA = F(SET["lambda_a2_over_3"])


def coeffs(xs):
    x,y,z = xs
    return (1/(x*y),1/(y*z),x*x+x*y+y*y,y*y+y*z+z*z)


def shape(xs,ys):
    x,y,z = xs
    left=(y*ys[1]-x*ys[0])/(y-x)
    right=(z*ys[2]-y*ys[1])/(z-y)
    return right/left


def hypothesis(xs,k,h,ell):
    a,b,c,d=coeffs(xs)
    return (1-k*h*b-ell*d)/(1-k*h*a-ell*c)


def row(xs,k,r):
    a,b,c,d=coeffs(xs)
    return [k*(b-r*a), d-r*c, 1-r]


def solve(a,b):
    det=a[0]*b[1]-b[0]*a[1]
    return ((a[2]*b[1]-b[2]*a[1])/det,(a[0]*b[2]-b[0]*a[2])/det)


def endpoint(st):
    n=st["n"]
    k=[0,(n+1)**2,n*n,0]
    mu=list(map(F,st["mass_coefficients"]))
    def f(i,r):
        return 1-mu[i]/r+k[i]*H/r**2-LAMBDA*r**2
    norm=[None,None,None,F(1)]
    for i in (2,1,0):
        r=RADII[i]
        assert 0 < f(i+1,r) < f(i,r)
        norm[i]=norm[i+1]*f(i+1,r)/f(i,r)
        assert norm[i]*f(i,r) == norm[i+1]*f(i+1,r)
    ys=[[norm[i+1]*f(i+1,r) for r in sites] for i,sites in enumerate(SITES)]
    shapes=[shape(x,y) for x,y in zip(SITES,ys)]
    assert shapes==[hypothesis(xs,k[i+1],H,LAMBDA) for i,xs in enumerate(SITES)]
    return {"enclosed_signed_q":[-(n+1),-n],"k":k[1:3],"rates_squared":ys,
            "time_matching":norm,"observed_shapes":shapes}


def ranges(xs,ys,eps):
    x,y,z=xs
    l=(y*ys[1]-x*ys[0])/(y-x)
    r=(z*ys[2]-y*ys[1])/(z-y)
    el,er=(y+x)/(y-x)*eps,(z+y)/(z-y)*eps
    assert l-el>0 and r-er>0
    return [(r-er)/(l+el),(r+er)/(l-el)]


def errors(before,after,eps):
    bounds=[ranges(x,y,eps) for x,y in zip(SITES,before["rates_squared"])]
    # Each of the four inequalities is linear in (h,ell) on positive slopes.
    # All four vertices are checked; same orientation and a bounded intersection
    # follow from convexity and a determinant with the same sign at all corners.
    determinants=[]
    vertices=[]
    for u,v in product(*bounds):
        a,b=row(SITES[0],9,u),row(SITES[1],16,v)
        determinants.append(a[0]*b[1]-a[1]*b[0])
        h,ell=solve(a,b)
        for xs,k in zip(SITES,(9,16)):
            a0,_,c0,_=coeffs(xs)
            assert 1-k*h*a0-ell*c0>0
        vertices.append((h,ell))
    assert min(determinants)*max(determinants)>0
    pred=[hypothesis(SITES[1],4,h,ell) for h,ell in vertices]
    alt=[hypothesis(SITES[1],16,h,ell) for h,ell in vertices]
    true_obs=ranges(SITES[1],after["rates_squared"][1],eps)
    den=[1-4*h*coeffs(SITES[1])[0]-ell*coeffs(SITES[1])[2] for h,ell in vertices]
    assert min(den)>0
    return {"error_per_squared_rate":eps,"h_outer_bounds":[min(x[0] for x in vertices),max(x[0] for x in vertices)],
            "predicted_after_outer":[min(pred),max(pred)],"measured_after_outer":true_obs,
            "rival_unchanged_field":[min(alt),max(alt)],"rival_excluded":true_obs[1]<min(alt) or max(alt)<true_obs[0]}


def evaluate():
    assert [float(x) for x in RADII]==[OLD["inner_radius"],OLD["fixed_bias_radius"],OLD["outer_radius"]]
    assert OLD["active_outer_integer_charges"]==[st["n"] for st in SET["states"]]
    before,after=map(endpoint,SET["states"])
    fitted=solve(*(row(xs,k,r) for xs,k,r in zip(SITES,before["k"],before["observed_shapes"])))
    assert fitted==(H,LAMBDA)
    assert before["observed_shapes"][0]==after["observed_shapes"][0]
    assert [hypothesis(xs,k,*fitted) for xs,k in zip(SITES,after["k"])]==after["observed_shapes"]
    # Field part of Misner-Sharp energy gain per interval, normalised by Delta.
    def field_energy(k):
        divider=2*(1/RADII[0]-1/RADII[2])
        return [j*(1/a-1/b)/divider for j,a,b in zip(k,RADII,RADII[1:])]
    energy_before=field_energy(before["k"])
    energy_after=field_energy(after["k"])
    assert [a-b for a,b in zip(energy_after,energy_before)]==[0,-4]
    scale=SET["scale_check"]
    h=scale["G"]*scale["elementary_charge"]**2/(4*math.pi*scale["epsilon0"]*scale["c"]**4*scale["a_m"]**2)
    x,y,_,_=coeffs(SITES[1])
    return {"calibrated_h_Lambda_a2_over_3":fitted,"before":before,"after":after,
            "ratio_outer_charge_coefficient":F(4,16),"inner_outer_field_energy_over_Delta":[energy_before,energy_after],
            "outer_shape_change":after["observed_shapes"][1]-before["observed_shapes"][1],
            "joint_calibration_error_boxes":[errors(before,after,F(e)) for e in SET["common_rate_errors_tested"]],
            "scale_example_elementary_at_one_cm":{"h":h,"outer_double_difference_to_first_order_at_zero_Lambda":-12*h*float(x-y)}}


def render(value):
    if isinstance(value,dict):return {k:render(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [render(x) for x in value]
    if isinstance(value,F):return float(f"{float(value):.13g}")
    return value


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    checking=ap.parse_args().check
    raw=(json.dumps(render(evaluate()),indent=2)+"\n").encode()
    dest=HERE/"results.json"
    if checking: assert dest.read_bytes()==raw
    else: dest.write_bytes(raw)
    print("2511",hashlib.sha256(raw).hexdigest()[:12])
