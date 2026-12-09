"""Indistinguishable full stationary operators at one separation, moving, separately powered compensators."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "independent_inputs.json").read_bytes())


def bisect(f, lo, hi):
    sign = f(lo) > 0
    assert (f(hi) > 0) != sign
    for _ in range(70):
        mid = (hi + lo) / 2
        if (f(mid) > 0) == sign:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def overlap(mass):
    distance = CFG["distance"]
    gamma = mass * CFG["delta_strength"]
    nodes, weights = np.polynomial.legendre.leggauss(CFG["quadrature_order"])
    widths = np.array(CFG["profile_widths"])
    values = []
    for sign in (1, -1):
        k = bisect(lambda x: x-gamma*(1+sign*math.exp(-x*distance)), 1e-10, 2.1*gamma)
        den = 2/k + 2*sign*math.exp(-k*distance)*(distance+1/k)
        row = np.zeros(len(widths))
        for left, right in ((0,distance/2), (distance/2,CFG["monitor_half_width"])):
            x = (left+right)/2 + (right-left)/2*nodes
            psi = np.exp(-k*abs(x-distance/2)) + sign*np.exp(-k*abs(x+distance/2))
            r = x[:,None]/widths
            deriv = (1-r*r)*np.exp(-r*r/2)
            row += (right-left) * ((weights*psi**2) @ deriv) / den
        values.append(row)
    return np.array(values)


def source_shape(x, coefficients):
    r = x[:,None] / np.array(CFG["profile_widths"])
    return x * (np.exp(-r*r/2) @ coefficients)


def grid_energy(mass, step, displacement, coefficients, state):
    radius = CFG["grid_half_width"]
    x = np.arange(-round(radius/step)+1, round(radius/step))*step
    hop = 1/(2*mass*step**2)
    # Keep the common base traps fixed in this differential test of the auxiliary actuator alone.
    diag = 2*hop + source_shape(x-displacement/2,coefficients) - source_shape(x+displacement/2,coefficients)
    diag[np.isclose(abs(x), CFG["distance"]/2,atol=1e-12,rtol=0)] -= CFG["delta_strength"]/step
    def above(e):
        piv = diag[0]-e
        neg = int(piv < 0)
        for value in diag[1:]-e:
            if abs(piv)<1e-13:
                piv=-1e-13
            piv = value-hop*hop/piv
            if abs(piv)<1e-13:
                piv=-1e-13
            neg+=piv<0
        return neg>state
    lo,hi = -20.,0.
    assert not above(lo) and above(hi)
    for _ in range(48):
        mid=(lo+hi)/2
        if above(mid):
            hi=mid
        else:
            lo=mid
    return (hi+lo)/2


def compute():
    base=overlap(CFG["mass_calibration"])
    c=np.cross(base[0],base[1])
    c*=CFG["peak_weight"]/max(abs(c))
    assert max(abs(base@c)) < 1e-12
    report=[]
    for m in [CFG["mass_calibration"],*CFG["held_masses"]]:
        forces=overlap(m)@c
        grid=[]
        for dx in CFG["grid_steps"]:
            h=CFG["step"]
            slopes=[-(grid_energy(m,dx,h,c,i)-grid_energy(m,dx,-h,c,i))/(2*h) for i in (0,1)]
            grid.append(slopes)
        assert max(abs(np.array(grid[-1])-forces))<0.0015
        if m != CFG["mass_calibration"]:
            assert abs(forces[0]-forces[1])>.01
        report.append({"mass":m,"extra_force_even_odd":forces.tolist(),"separate_grid_force":grid})
    return {"weights":c.tolist(),"responses":report}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(i,j) for i,j in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-5,abs_tol=3e-7)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=compute()
    dest=ROOT/"independent_results.json"
    if args.check:
        assert close(result,json.loads(dest.read_bytes()))
        print("3521 common spectrum, calibrated two pressures and independent material test passed")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
