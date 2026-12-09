"""Two neutral periods of the conformal SU(5) curve, using independent open and closed contours."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial

HERE = Path(__file__).resolve().parent
SQRT_H = .0004


def all_roots(a, s):
    # Solve in the coordinate locally centered at the cluster, then Newton refine.
    roots = []
    for sign in (1, -1):
        for center, multiplicity in [(3*a,2),(-2*a,3)]:
            x = Polynomial([center, 1.])
            poly = (x-3*a)**2*(x+2*a)**3-sign*s*x**5
            starts = sorted(poly.roots(), key=abs)[:multiplicity]
            for offset in starts:
                z = complex(center+offset)
                for _ in range(4):
                    p = (z-3*a)**2*(z+2*a)**3
                    dp = (z-3*a)*(z+2*a)**2*(5*z-5*a)
                    z -= (p-sign*s*z**5)/(dp-5*sign*s*z**4)
                roots.append((sign, multiplicity, z))
    return roots


def cont_sqrt(values):
    return np.sqrt(np.abs(values))*np.exp(.5j*np.unwrap(np.angle(values)))


def numerator(x,a):
    return 30*a*a*(x-3*a)*(x+2*a)**2


def cycle(a, s, n, opposite_factors=False):
    roots = all_roots(a,s)
    candidates = [(i,z) for i,(sign,order,z) in enumerate(roots) if sign==1 and order==n]
    if opposite_factors:
        rightmost = max(candidates,key=lambda item: item[1].real)
        upper = next((i,z) for i,(sign,order,z) in enumerate(roots)
                     if sign==-1 and order==2 and z.imag>0)
        pair = [rightmost,upper]
    elif n==2:
        pair = sorted(candidates,key=lambda item: item[1].real)
    else:
        pair = sorted([item for item in candidates if abs(item[1].imag)>1e-14],
                      key=lambda item: item[1].imag)
    (left_id, left), (right_id, right) = pair
    others = [z for i,(_,_,z) in enumerate(roots) if i not in (left_id,right_id)]
    center = 3*a if n==2 else -2*a
    # Lift the chord out and back on the two sheets. With u=(1-cos(theta))/2
    # the endpoint square roots cancel without evaluating y near either zero.
    theta = (np.arange(1024)+.5)*math.pi/1024
    x = left+(right-left)*(1-np.cos(theta))/2
    other_poly = np.full(x.shape, 1-s*s, dtype=complex)
    for z in others:
        other_poly *= x-z
    dx_over_y = (math.pi/1024)/(1j*cont_sqrt(other_poly))
    neutral = np.sum(2*dx_over_y*numerator(x,a)/(2j*math.pi))
    winding = np.sum(2*dx_over_y*numerator(x,a)/x/(2j*math.pi))
    # Direct independent ellipse; its interior must contain exactly this pair.
    mid, delta = (left+right)/2,(right-left)/2
    def is_inside(z):
        u = (z-mid)/delta
        return (u.real/1.08)**2 + (u.imag/.18)**2 < 1.
    assert all(is_inside(z) for z in (left,right)) and not any(map(is_inside,others))
    theta = 2*math.pi*np.arange(4096)/4096
    x = mid+delta*(1.08*np.cos(theta)+.18j*np.sin(theta))
    dx = delta*(-1.08*np.sin(theta)+.18j*np.cos(theta))*(2*math.pi/4096)
    p = (x-3*a)**2*(x+2*a)**3
    y = cont_sqrt((p-s*x**5)*(p+s*x**5))
    dlog = numerator(x,a)/x/y*dx/(2j*math.pi)
    z_loop = np.sum(x*dlog)
    w_loop = np.sum(dlog)
    expected = 1. if opposite_factors else 0.
    assert abs(abs(w_loop)-expected)<2e-10 and abs(abs(winding)-expected)<2e-9
    assert abs(abs(neutral)-abs(z_loop))<2e-9*a
    if opposite_factors:
        return {"abs_Z":float(abs(z_loop)), "abs_dlog_winding":float(abs(w_loop)),
                "abs_Z_minus_center_winding":float(abs(z_loop-center*w_loop)),
                "endpoints":[[z.real,z.imag] for z in (left,right)]}
    scale = (s*abs(center)**5/(5*a)**(5-n))**(1/n)
    beta_arg = (n+1)/(2*n)
    beta = math.gamma(beta_arg)*math.gamma(.5)/math.gamma(beta_arg+.5)
    chord = 2. if n==2 else math.sqrt(3)
    local_period = scale*chord*beta/(2*math.pi)
    return {"order":n, "endpoints":[[z.real,z.imag] for z in (left,right)],
            "curve_scale":scale, "abs_Z_chord":float(abs(neutral)),
            "abs_Z_ellipse":float(abs(z_loop)), "abs_dlog_winding":float(abs(w_loop)),
            "pure_local_abs_Z":local_period, "ratio_full_to_local":float(abs(z_loop)/local_period)}


def calculate():
    rows = []
    for a,s in [(1.,SQRT_H),(2.,SQRT_H),(1.,SQRT_H/16),(1.,SQRT_H/256)]:
        pair = [cycle(a,s,n) for n in (2,3)]
        rows.append({"a":a,"sqrt_h":s,"cycles":pair,
                     "Z3_over_Z2":pair[1]["abs_Z_ellipse"]/pair[0]["abs_Z_ellipse"]})
    for i in (0,1):
        p1 = rows[0]["cycles"][i]; p2 = rows[1]["cycles"][i]
        assert abs(p2["abs_Z_ellipse"]/p1["abs_Z_ellipse"]-2)<2e-9
        assert abs(rows[-1]["cycles"][i]["ratio_full_to_local"]-1)<abs(p1["ratio_full_to_local"]-1)
    return {"differential":"x d log[(P+y)/(sqrt(h) x^5)]/(2 pi i)",
            "nonzero_winding_control_a1":cycle(1.,SQRT_H,2,opposite_factors=True),
            "deformation_t":0, "samples":rows}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,abs_tol=4e-11,rel_tol=3e-8)
    return a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data=calculate()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert equal(data,json.loads(path.read_bytes()))
        print("3324 independent Seiberg-Witten cycles passed")
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
