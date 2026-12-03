"""Compact, self-balanced source packages at the two finite axial baselines."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def fields(source, height):
    rel = np.asarray(source) - np.array([0., 0., height])
    d = np.linalg.norm(rel)
    e = rel / d
    n = np.array([0., 0., 1.])
    hessian = -3 / d**4 * (np.outer(n,e) + np.outer(e,n)
                       + e[2] * (np.eye(3) - 5*np.outer(e,e)))
    return e[2]/d**2, hessian, d


def spherical_mean(source, probe_z, radius):
    nodes, weights = np.polynomial.legendre.leggauss(16)
    total = 0.
    for h, w in zip(nodes, weights):
        for az in range(32):
            rad = math.sqrt(1-h*h)
            ang = 2*math.pi*az/32.
            disp = radius*np.array([rad*math.cos(ang), rad*math.sin(ang), h])
            total += w*fields(source-disp,probe_z)[0]/64
    return total


def compact_witness(x, heights, ell, budget):
    matrices = [fields(x,z)[1] for z in heights]
    h0, h1 = (matrices[0] - matrices[k] for k in (1,2))
    radial_weight = -h0[1,1] / (h0[0,0]-h0[1,1])
    assert 0 < radial_weight < 1
    p = np.sqrt([radial_weight,1-radial_weight,0.])
    first = float(p @ h0 @ p)
    holdout = float(p @ h1 @ p)
    assert abs(first) < 1e-12 and abs(holdout) > 1
    # Phi=A(1-r²/ell²)_+^5.  |tr S|<=180 A/ell² throughout the ball.
    amplitude = budget/(240*math.pi*ell)
    moment = 1024*math.pi*amplitude*ell**3/9009
    points, weights = np.polynomial.legendre.leggauss(28)
    radii=(points+1)/2
    integral=4*math.pi*amplitude*ell**3*np.dot(weights/2,radii**2*(1-radii**2)**5)
    assert abs(integral/moment-1)<1e-12
    return dict(radial_axis_cos_squared=radial_weight, hessian_residuals=[first,holdout],
                amplitude_J_per_m=amplitude, potential_integral_J_m2=moment,
                baseline_pair_normalized_half_difference=[-moment*first,-moment*holdout])


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    old=json.loads((HERE/cfg["previous_geometry"]).read_bytes())
    r,a,b=(old[key] for key in ("radius_m","radial_width_m","vertical_height_m"))
    ell=cfg["package_radius_m"]
    probe=cfg["spherical_probe_radius_m"]
    budget=cfg["half_difference_complete_residual_budget_J"]
    gap=old["gap_J"]
    scale=old["G_SI"]/old["c_m_per_s"]**2
    heights=old["test_heights_m"]+[cfg["second_baseline_height_m"]]
    steps=cfg["signed_cold_steps"]
    corners=[(np.array([r+s*a/2, 0., u*b/2]),s*u) for s in (-1,1) for u in (-1,1)]
    nominal=[]; near=[]
    for z in heights:
        nominal.append(sum(sign*fields(x,z)[0] for x,sign in corners)*gap*steps)
        near.append(min(fields(x,z)[2] for x,_ in corners)-ell)
    nominal=np.array(nominal)
    primary, secondary=nominal[0]-nominal[1], nominal[0]-nominal[2]
    ratio=secondary/primary
    assert min(near)>probe
    sphere_difference=max(abs(spherical_mean(x,z,probe)-fields(x,z)[0])
                          for x,_ in corners for z in heights)
    assert sphere_difference<1e-12
    magnitudes=3/np.array(near)**4
    one=magnitudes[0]+magnitudes[1]
    linear=np.dot(abs(np.array([1-ratio,ratio,-1.])),magnitudes)
    ratio_radius=budget*ell**2*linear/(abs(primary)-budget*ell**2*one)
    # Independent point-source Yukawa comparator; support theorem assumes Newton's kernel.
    def screened(z):
        return sum(sign*fields(x,z)[0]*(1+fields(x,z)[2]/.5)
                   *math.exp(-fields(x,z)[2]/.5) for x,sign in corners)
    screened_ratio=(screened(heights[0])-screened(heights[2]))/(screened(heights[0])-screened(heights[1]))
    separation=abs(ratio-screened_ratio)
    critical=separation*abs(primary)/(linear+separation*one)
    assert ratio_radius<separation
    witness=compact_witness(np.array([r-a/2,0.,b/2]),heights,ell,budget)
    def rounded(o):
        if isinstance(o,dict):
            return {k:rounded(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)):
            return [rounded(v) for v in o]
        if isinstance(o,(float,np.floating)):
            return float(f"{o:.10g}")
        return o
    witness["hessian_residuals"][0]=0.
    witness["baseline_pair_normalized_half_difference"][0]=0.
    return rounded(dict(normalized_signals_J_per_m2=[primary,secondary],
                  SI_signals=[scale*primary,scale*secondary],nearest_external_distance_m=near,
                  newton_ratio=ratio,first_error_coefficient_m_minus4=one,
                  paired_error_coefficient_m_minus4=linear,source_B_ell_squared_J_m2=budget*ell**2,
                  paired_error_m_per_s2=scale*linear*budget*ell**2,
                  conservative_newton_ratio_interval=[ratio-ratio_radius,ratio+ratio_radius],
                  yukawa_point_comparator=screened_ratio,
                  B_ell2_threshold_to_exclude_that_central_value_J_m2=critical,
                  compact_directional_witness=witness))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    audit=parser.parse_args().check
    data=run()
    payload=json.dumps(data,sort_keys=True,indent=2)+"\n"
    path=HERE/"results.json"
    if audit:
        assert json.loads(path.read_bytes())==data
    else:
        path.write_bytes(payload.encode())
    print(hashlib.sha256(payload.encode()).hexdigest()[:12])
