"""Ricci tomography, a finite-duration nongravitational twin, and a radar holdout."""

import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path


HERE = Path(__file__).resolve().parent


def isotropy(lines):
    total = sum(w for _,w in lines)
    return [[sum(F(w*k[i]*k[j], total*sum(a*a for a in k)) for k,w in lines)
             for j in range(3)] for i in range(3)]


def acceleration(x,y,dy):
    # Dimensionless central proper time x=k*tau, linearized transverse displacement.
    q = math.cos(x)/(math.cos(x)+x*math.sin(x))
    return -q*(y-x*dy)


def solve_jacobi(final, y0, dy0):
    h = final/200
    y,dy = y0,dy0
    for step in range(200):
        x = step*h
        f1,v1 = dy,acceleration(x,y,dy)
        f2,v2 = dy+h*v1/2,acceleration(x+h/2,y+h*f1/2,dy+h*v1/2)
        f3,v3 = dy+h*v2/2,acceleration(x+h/2,y+h*f2/2,dy+h*v2/2)
        f4,v4 = dy+h*v3,acceleration(x+h,y+h*f3,dy+h*v3)
        y += h*(f1+2*f2+2*f3+f4)/6
        dy += h*(v1+2*v2+2*v3+v4)/6
    return y


def check():
    old = json.loads((HERE.parent/"1904/inputs.json").read_bytes())
    assert old["shear_end"] == 4 and old["additional_native_excitations"] == 6
    low = [((1,0,0),1),((0,1,0),1),((0,0,1),1)]
    high = [((1,4,0),465),((1,-4,0),17),((4,-1,0),448),((1,0,4),255),((1,0,-4),255)]
    wanted = [[F(int(i==j),3) for j in range(3)] for i in range(3)]
    assert isotropy(low) == isotropy(high) == wanted
    vl2,vh2 = F(1,2),F(17,18)
    # Transporting each tensor coefficient separately tests all local Ricci tensors.
    for x,trace in ((1,0),(0,1)):
        null = x+F(trace,3)
        al = (x+vl2*trace/3)/(1-vl2)
        ah = (x+vh2*trace/3)/(1-vh2)
        assert (7*ah-71*al)/16 == 7*null-4*al == 71*null-4*ah == trace-x
        assert ah-al == 16*null
    rapidity_cos = 3  # opposite 3*kappa velocities in the same local lab
    relative = math.sqrt(1-1/rapidity_cos**2)
    rows = []
    for x in (.1,.2,.4):
        flat = relative*x
        curved = math.asin(relative*math.sin(x))
        # Independent embedding: central-time x parametrizes the reflection,
        # reporter proper time z; optical coordinate is atan(sinh(rho)*sin z).
        z = math.atan(math.tan(x)/rapidity_cos)
        optical = math.atan(math.sqrt(rapidity_cos**2-1)*math.sin(z))
        assert abs(curved-optical) < 1e-14
        assert abs(solve_jacobi(x,1,0)-math.cos(x)) < 1e-11
        assert abs(solve_jacobi(x,0,1)-x) < 1e-12
        rho_mass_ratio = 1/(math.cos(x)+x*math.sin(x))
        rows.append({"k_midpoint_time":x,"parallel_volume_ratio_both":round(math.cos(x)**3,11),
                     "flat_mass_on_centre_over_launch":round(rho_mass_ratio,11),
                     "angular_fan_flat_over_initial_speed_in_k_units":x,
                     "angular_fan_spaceform_in_k_units":round(math.sin(x),11),
                     "k_radar_flat":round(flat,11),"k_radar_spaceform":round(curved,11),
                     "k_radar_gap":round(flat-curved,11),
                     "k_emission_and_return_spaceform":[round(x-curved,11),round(x+curved,11)]})
    return {"positive_and_negative_each_axis":True,"high_weight_denominator":1440,
            "gamma_squared":[2,18],"R_from_two_massive_means":"(7 A_h - 71 A_l)/16",
            "R_from_light_and_low":"7 N - 4 A_l","light_holdout":"(A_h - A_l)/16",
            "origin_ricci_source_comparison_in_k_squared":{
                "true_R_flat":0,"true_R_constant_curvature":-12,
                "all_initial_parallel_massive_apparent_A":3,"all_null_A":0},
            "relative_speed_low_opposite":round(relative,12),"finite_holdouts":rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    out = check()
    data = json.dumps(out, ensure_ascii=False, indent=2)+"\n"
    path = HERE/"independent_results.json"
    if args.check:
        if out != json.loads(path.read_bytes()):
            raise SystemExit("Stored results differ")
    else:
        path.write_text(data,encoding="utf8")
    print(hashlib.sha256(data.encode()).hexdigest()[:12], "Ricci, local matter force, opposite-beam radar")
