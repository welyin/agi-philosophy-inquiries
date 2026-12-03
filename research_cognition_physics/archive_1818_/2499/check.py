"""One recorded source, two retarded gates and the finite-window single-temperature test."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def current_kernel(separation, x):
    if x == 0:
        return separation**-2
    k = math.sqrt(x)
    return x / (4.0*np.sinh(k*separation/2.0)**2)


def gated(x, order):
    t, weights = np.polynomial.legendre.leggauss(order)
    weights *= (1-t*t)**4
    weights /= np.sum(weights)
    radius = DATA["gate_radius"]
    u = DATA["gate_centres"][0] + radius*t
    v = DATA["gate_centres"][1] + radius*t
    return float(weights @ current_kernel(v[:,None]-u[None,:], x) @ weights)


def profile(u, kappa):
    flat, outer = DATA["plateau_and_outer_half_width"]
    t = np.clip((outer-abs(u))/(outer-flat),0,1)
    weight = t**4 * (35 - 84*t + 70*t**2 - 20*t**3)
    d = -np.sign(u)/(outer-flat)
    w1 = 140*t**3*(1-t)**3 * d
    w2 = 420*t**2*(1-t)**2*(1-2*t)*d**2
    return -kappa*u*weight, -kappa*(weight+u*w1), -kappa*(2*w1+u*w2)


def trajectory(kappa, steps):
    outer = DATA["plateau_and_outer_half_width"][1]
    u = np.linspace(-outer,outer,steps+1)
    step = u[1]-u[0]
    z,z1,z2 = profile(u,kappa)
    flux = (z1*z1-2*z2)/(48*math.pi)
    pp = np.exp(z)
    p = np.concatenate(([0.0],np.cumsum(step*(pp[:-1]+pp[1:])/2.0)))

    def integral(values):
        return float(np.sum(step*(values[:-1]+values[1:])/2.0))
    energy = integral(flux)
    work_bound = integral(z1*z1)/(48*math.pi)
    np.testing.assert_allclose(energy,work_bound,atol=2e-9)
    np.testing.assert_allclose(integral(flux*np.exp(-z/2)),0,atol=1e-8)
    # An interval crossing the switching transient has a calculable ray distance.
    # Recover it from the energy flux in the same interval with zero/one initial data.
    curvature = 12*math.pi*flux
    _,zm1,zm2 = profile((u[1:]+u[:-1])/2,kappa)
    midpoint = (zm1*zm1-2*zm2)/4
    radius = 0.
    velocity = 1.
    for a,m,b in zip(curvature[:-1],midpoint,curvature[1:]):
        q1 = a*radius
        v2 = velocity + step*q1/2
        q2 = m*(radius + step*velocity/2)
        v3 = velocity + step*q2/2
        q3 = m*(radius + step*v2/2)
        v4 = velocity + step*q3
        q4 = b*(radius + step*v3)
        radius += step*(velocity+2*v2+2*v3+v4)/6
        velocity += step*(q1+2*q2+2*q3+q4)/6
    ray_length = (p[-1]-p[0])/math.sqrt(pp[0]*pp[-1])
    optical_residual = abs(radius-ray_length)
    assert optical_residual < 6e-8, (steps, optical_residual)
    return {"total_outgoing_energy":energy, "total_negative_flux_magnitude":integral(np.maximum(-flux,0)),
            "max_abs_mirror_speed":float(np.max(abs(np.tanh(z/2)))),
            "whole_run_optical_interval":float(ray_length),
            "flux_ode_vs_ray_absolute_difference":float(optical_residual)}


def evaluate():
    records=json.loads((HERE.parent/"2495"/"results.json").read_text(encoding="utf-8"))
    tables=records["all_starts"]["tables_in_00_01_10_11_order"]
    active, inactive = DATA["even_and_odd_kappa"]
    x1,x0 = active*active,inactive*inactive
    span = np.diff(DATA["gate_centres"])[0]
    smin,smax = span-2*DATA["gate_radius"],span+2*DATA["gate_radius"]
    assert 0 < smin < smax
    assert max(abs(np.array(DATA["gate_centres"])))+DATA["gate_radius"] < DATA["plateau_and_outer_half_width"][0]
    factor = smin**2/(4*math.pi**2)
    curvature_bound = 2*current_kernel(smax,max(x1,x0))*(factor/(1+factor*max(x1,x0)))**2
    rows={}
    for name,table in tables.items():
        w=table[0]+table[3]
        x=w*x1+(1-w)*x0
        mixed=w*gated(x1,48)+(1-w)*gated(x0,48)
        single=gated(x,48)
        np.testing.assert_allclose(single,gated(x,32),rtol=2e-14)
        gap=mixed-single
        variance=w*(1-w)*(x1-x0)**2
        assert gap >= curvature_bound*variance/2 > 0
        rows[name]={"even_fraction":w, "outgoing_plateau_flux":x/(48*math.pi),
                    "kappa_inferred_only_from_mean_flux":math.sqrt(x),
                    "gated_correlation_mixture":mixed,"gated_flux_matched_thermal_correlation":single,
                    "gap":gap,"variance_kappa_squared":variance}
    np.testing.assert_allclose(rows["joint_at_0"]["even_fraction"]-rows["joint_fully_logged"]["even_fraction"],
                               1/(12*math.pi**2),atol=2e-9)
    # The independently timed active echo is not invariant under a projective change.
    width=1.5
    y=-math.expm1(-active*width)/active
    yp=math.exp(-active*width)
    gamma=.25
    transformed=y/(1+gamma*y)
    normal=y/math.sqrt(yp)
    derived=transformed/math.sqrt(yp/(1+gamma*y)**2)
    np.testing.assert_allclose(normal,derived,atol=1e-14)
    assert abs(y-transformed)>.01
    runs={}
    for name,k in (("even",active),("odd",inactive)):
        coarse=trajectory(k,8192)
        fine=trajectory(k,16384)
        for key in fine:
            assert abs(fine[key]-coarse[key]) < 2e-4
        runs[name]=fine
    def rounded(tree):
        if isinstance(tree,dict):
            return {k:rounded(v) for k,v in tree.items()}
        return round(float(tree),10)
    return rounded({"records_and_window_tests":rows,"uniform_lower_bound_on_kernel_second_derivative":curvature_bound,
                    "one_sided_mirror_energy_and_optics":runs,"finite_window_radar":{"original_echo":y,
                    "projective_echo":transformed,"common_projective_optical_interval":normal,
                    "vacuum_subtracted_chiral_interval_entropy":math.log(normal/width)/6}})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    verify=parser.parse_args().check
    payload=json.dumps(evaluate(),indent=2)+"\n"
    target=HERE/"results.json"
    if verify:
        assert target.read_text(encoding="utf-8")==payload
    else:
        target.write_text(payload,encoding="utf-8")
    print("2499",hashlib.sha256(payload.encode()).hexdigest()[:12])
