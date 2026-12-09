"""Two compact retarded-time pulses of the same scalar field on one null surface."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def evolve(a, shifts, grid, pulse, smear):
    left = -2+min(shifts)
    def rhs(u,s):
        dr,v,offset = s[:3]
        r,eta = 1+dr,u+offset
        values = [pulse(u-shift) for shift in shifts]
        assert sum(df!=0 or f!=0 for f,df in values)<=1
        density = sum(df*df for f,df in values)
        source = (r*a)**2*density
        modular = (r*a)**2*sum((r*df+v*f)**2 for f,df in values)
        overlaps = [-smear(eta-reader)*(r*df+v*f)
                    for reader in shifts for f,df in values]
        return np.array([v,-a*a*r*density/36000,-dr*(2+dr)/r**2,
                         -source,u*source,-modular,eta*modular,-v*v,u*v*v,*overlaps])
    step = -1/grid
    s = np.zeros(9+len(shifts)**2)
    for k in range((-1-left)*grid):
        u = -1+k*step
        j = rhs(u,s)
        m = rhs(u+step/2,s+step*j/2)
        b = rhs(u+step/2,s+step*m/2)
        y = rhs(u+step,s+step*b)
        s += step*(j+2*m+2*b+y)/6
    dr,v,_,flux,B,slope,M,v2,m_v2 = s[:9]
    r = 1+dr
    geom_base = 18000*(-2*left*r*v+2*m_v2+dr*(2+dr))
    geom_slope = 36000*(r*v+v2)
    mat=np.array([[B,flux],[geom_base,geom_slope],[M,slope]])
    np.testing.assert_allclose(mat[0],mat[1],rtol=1e-9)
    return mat, s[9:].reshape(len(shifts),len(shifts))


def calculate():
    cfg=read("inputs.json")
    single = read(cfg["one_pulse_results"])
    origin=read(cfg["old_source"])
    assert set(origin["terminal_positions"])==set(cfg["horizon_endpoints"])
    spec = importlib.util.spec_from_file_location("pulse",HERE/cfg["pulse_code"])
    engine=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    def smear(u):
        x=u+2
        return x*(1-x)*(1-2*x) if 0<x<1 else 0.
    shifts=cfg["pulse_time_shifts"]
    a=cfg["amplitude"]
    areas=cfg["coordinate_areas"]
    grid=cfg["grid_per_unit"]
    old,_=evolve(a,[0],grid,engine.pulse,smear)
    matching=next(row for row in single["rows"] if row["amplitude"]==a)
    np.testing.assert_allclose(old,matching["per_area_B_Y_M_base_and_slope"],rtol=1e-10)
    mat,overlaps=evolve(a,shifts,grid,engine.pulse,smear)
    reduced,_=evolve(a,shifts,grid//2,engine.pulse,smear)
    np.testing.assert_allclose(mat,reduced,rtol=3e-8)
    assert np.count_nonzero(overlaps-np.diag(np.diag(overlaps)))==0
    variance=single["vacuum_variance"]
    q=a*a
    min_r=1-.008*q
    bound = (single["bypass_overlap_error"]+2*(.25*.008*q+
             3*(1/min_r**2-1))+.25*.002*q)
    centers=[]
    intervals=[]
    for i,area in enumerate(areas):
        def hit(I):
            return (1+math.erf(a*math.sqrt(area)*I/math.sqrt(2*variance)))/2
        center=hit(overlaps[i,i])
        limits=[hit(single["bypass_overlap_center"]+s*bound) for s in [-1,1]]
        assert limits[0]<=center<=limits[1]
        centers.append(center)
        intervals.append(limits)
    effect=cfg["complete_pointer_misread_probability"]
    product_margin=4*effect
    assert math.isclose(product_margin,cfg["ideal_to_actual_sign_product_margin"])
    shared=[math.prod(2*pair[end]-1 for pair in intervals)+sign*product_margin
            for end,sign in [(0,-1),(1,1)]]
    def retained(p):
        return math.log(2)+p*math.log(p)+(1-p)*math.log1p(-p)
    info = sum(retained(pair[0]-effect) for pair in intervals)
    assert info>math.log(2)
    stats=cfg["product_sample_halfwidth"]
    samples=math.ceil(2*math.log(4/cfg["two_menu_failure"])/stats**2)
    assert shared[0]-stats>product_margin+stats
    strip=cfg["transverse_opposite_patch_test"]
    strip_conditional=strip["edge_length"]/(2*strip["width"])*(2*a*strip["pulse_value"])**2
    robust_radius=2*sum(1-p[0]+effect for p in intervals)
    assert 1-robust_radius-stats>robust_radius+stats
    return {"old_single_pulse_base_and_slope":old.tolist(),
            "two_pulse_per_area_B_Y_M_at_endpoints":
                [(mat@np.array([1.,h])).tolist() for h in cfg["horizon_endpoints"]],
            "overlap_matrix":overlaps.tolist(),"uniform_overlap_error":bound,
            "ideal_sign_rate_per_port":centers,"certified_ideal_sign_rate_intervals":intervals,
            "ideal_shared_sign_product":math.prod(2*p-1 for p in centers),
            "shared_product_interval_before_sampling":shared,
            "independent_product_interval_before_sampling":[-product_margin,product_margin],
            "independent_sign_information_lower_nats":info,"one_shared_bit_upper_nats":math.log(2),
            "two_menu_product_radius_from_source_signs_without_noise_independence":robust_radius,
            "added_Tuv_integrated_physical_area_per_opposite_edges":strip_conditional,
            "added_Tuv_integrated_physical_area_average":strip_conditional*strip["probability_opposite"],
            "samples_per_menu":samples}


def verify(actual,recorded):
    for k in actual:
        np.testing.assert_allclose(actual[k],recorded[k],rtol=2e-9,atol=1e-13)
    assert actual.keys()==recorded.keys()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=calculate()
    if parser.parse_args().check:
        verify(result,read("results.json"))
        print("2909 two null pulses, old regression, joint sign and entropy gap passed")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
