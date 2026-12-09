"""A single sign on a finite patch of the old null half-plane: flux, record and entropy."""
import argparse
import importlib.util
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def smear(eta):
    x = eta+2
    return x*(1-x)*(1-2*x) if 0 < x < 1 else 0.


def vacuum_variance():
    # In the interior square the divided difference of x-3x²+2x³ is polynomial.
    terms = {(0,0):1,(1,0):-3,(0,1):-3,(2,0):2,(1,1):2,(0,2):2}
    interior = sum(Fraction(c*d,(i+k+1)*(j+l+1)) for (i,j),c in terms.items()
                   for (k,l),d in terms.items())
    # Exterior contributes 2 int_0^1 x(1-x)(1-2x)^2 dx.
    exterior = 2*(Fraction(1,2)-Fraction(5,3)+2-Fraction(4,5))
    return float(interior+exterior)/(8*math.pi)


def run_surface(a, n, pulse):
    def rhs(u, s):
        dr, v, shift = s[:3]
        r, eta = 1+dr, u+shift
        f, df = pulse(u)
        src = (a*r*df)**2
        mod = (a*r*(r*df+v*f))**2
        return np.array([v, -a*a*r*df**2/36000, -dr*(2+dr)/r**2,
                         -src, u*src, -mod, eta*mod, -v*v, u*v*v,
                         -smear(eta)*(r*df+v*f)])
    s = np.zeros(10)
    step = -1/n
    for i in range(n):
        u = -1+i*step
        k = rhs(u,s)
        m = rhs(u+step/2,s+step*k/2)
        j = rhs(u+step/2,s+step*m/2)
        z = rhs(u+step,s+step*j)
        s += step*(k+2*m+2*j+z)/6
    dr,v,_,src,base,mod,m_base,v2,m_v2,overlap = s
    slope_y = 36000*((1+dr)*v+v2)
    base_y = 18000*(4*(1+dr)*v+2*m_v2+dr*(2+dr))
    return np.array([[base,src],[base_y,slope_y],[m_base,mod]]), overlap


def compute():
    cfg = read("inputs.json")
    old = read(cfg["old_surface"])
    reference = read(cfg["old_surface_results"])
    spec = importlib.util.spec_from_file_location("old_surface",HERE/cfg["pulse_code"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    p0,p1 = [row["flag"] for row in read(cfg["thermal_receipts"])["cases"]]
    n_bypass = cfg["bypass_grid"]
    overlap0 = math.fsum(-module.pulse(-2+(k+.5)/n_bypass)[0] *
                         (1-6*(k+.5)/n_bypass+6*((k+.5)/n_bypass)**2)
                         for k in range(n_bypass))/n_bypass
    variance = vacuum_variance()
    e = (old["calibration_error"]+old["other_source_error"]+old["noise_radii"]*
         old["noise_sigma"]+old["rounding_step"]/2)
    rows = []
    for a,area in cfg["cases"]:
        mat, overlap = run_surface(a,cfg["grid"],module.pulse)
        half, _ = run_surface(a,cfg["grid"]//2,module.pulse)
        np.testing.assert_allclose(mat,half,rtol=3e-8)
        np.testing.assert_allclose(mat[0],mat[1],rtol=1e-9)
        if a==1:
            np.testing.assert_allclose(mat,reference["base_and_shift_per_unit_B_Y_M"],rtol=1e-9)
        q = a*a
        min_r = 1-.002*q
        overlap_error = 12/(4*n_bypass)+2*(1/min_r**2-1)+.00125*q
        assert abs(overlap-overlap0) <= overlap_error
        def phi(value):
            return (1+math.erf(value/math.sqrt(2)))/2
        sign_interval = [phi(a*math.sqrt(area)*(overlap0+h)/math.sqrt(variance))+noise
                         for h,noise in [(-overlap_error,-cfg["readout_probability_error"]),
                                          (overlap_error,cfg["readout_probability_error"])]]
        agree = phi(a*math.sqrt(area)*overlap/math.sqrt(variance))
        assert 1>sign_interval[1]>=agree>=sign_interval[0]>.5
        lower = sign_interval[0]
        accessible = math.log(2)+lower*math.log(lower)+(1-lower)*math.log1p(-lower)
        K0 = 2*math.pi*area*mat[2,0]
        # Prior analytic bound |M0/B0-1|<.005 and E>=4 apply for 0<a<=1.
        rigorous_K_lower = 2*math.pi*area*.995*4*min_r**2*q
        thermal_lower = (p0-p1-4*old["flag_probability_absolute_error"])*4*min_r**2*q-2*e
        rows.append({"amplitude":a,"area":area,"per_area_B_Y_M_base_and_slope":mat.tolist(),
                     "K0":K0,"minimum_Dmix_from_one_bit_at_K0":max(0,K0-math.log(2)),
                     "rigorous_K0_lower":rigorous_K_lower,
                     "rigorous_Dmix_lower":max(0,rigorous_K_lower-math.log(2)),
                     "source_history_difference_per_area":(p0-p1)*mat[0,1],
                     "certified_source_history_separation_per_area":thermal_lower,
                     "sign_match_rate":agree,"sign_match_with_calibrated_error":sign_interval,
                     "accessible_sign_information_lower_nats":accessible})
    return {"bypass_overlap_center":overlap0,"bypass_overlap_error":12/(4*n_bypass),
            "vacuum_variance":variance,"rows":rows}


def check(result, other):
    if isinstance(result, dict):
        assert result.keys()==other.keys()
        for k in result:
            check(result[k],other[k])
    elif isinstance(result, list) and result and isinstance(result[0],dict):
        assert len(result)==len(other)
        for r,s in zip(result,other):
            check(r,s)
    else:
        np.testing.assert_allclose(result,other,rtol=2e-9,atol=2e-13)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=compute()
    if parser.parse_args().check:
        check(result,read("results.json"))
        print("2906 fixed surface, finite-patch sign and calibrated thermal histories passed")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
