"""One physical cutoff and species count for both charged equilibrium profiles."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("radial3308", HERE.parent / "3308" / "check.py")
radial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(radial)
PI = math.pi


def quad_nodes(edges, order):
    a, w = leggauss(order)
    return tuple(np.concatenate(parts) for parts in zip(*[
        ((lo+hi+(hi-lo)*a)/2, (hi-lo)*w/2) for lo, hi in zip(edges, edges[1:])]))


def kernels(cfg, n):
    tau = cfg["proper_time"]
    end = cfg["integration_end_in_decay_lengths"]
    ps = [0, 0.125, 0.5, 1] + list(2.**np.arange(1,16))
    k2, dw = quad_nodes([p for p in ps if p < end/tau] + [end/tau], n)
    measure = k2*dw/(16*PI**2)
    c = np.exp(-tau*(1+k2))/(1+k2)
    # In 4D rotational symmetry, each component contributes one quarter of |grad_p C|^2.
    grad_bound = measure @ (4*k2*c**2*(tau+1/(1+k2))**2)/32
    cubic_bound = (measure @ (c**3))/6
    tadpole = measure @ c
    st, ds = quad_nodes([tau]+[2.**k for k in range(-9,6)]+[end], n)
    heat = ds*np.exp(-st)/(32*PI**2*st**3)
    assert abs(tadpole-np.sum(2*st*heat)) < 1e-10
    return c, measure/2, cubic_bound, grad_bound, tadpole, st, heat


def uniform(y, kernel):
    c, weight, _, _, _, st, heat = kernel
    z = y[:,None]*c
    log_residual = np.log1p(z)-z+z*z/2
    ii = z < 0.015
    b = z[ii]
    log_residual[ii] = b**3*(1/3+b*(-1/4+b*(1/5+b*(-1/6+b*(1/7-b/8)))))
    primary = log_residual @ weight
    primary_slope = ((z*z/(1+z))*c) @ weight
    z = y[:,None]*st
    heat_rem = -np.expm1(-z)-z+z*z/2
    heat_d = np.expm1(-z)+z
    ii = z < 0.015
    b = z[ii]
    heat_rem[ii] = b**3*(1/6+b*(-1/24+b*(1/120+b*(-1/720+b/5040))))
    heat_d[ii] = b**2*(1/2+b*(-1/6+b*(1/24+b*(-1/120+b/720))))
    return primary, primary_slope, heat_rem @ heat, (heat_d*st) @ heat


def cumsum_trap(v, h):
    return np.r_[0., np.cumsum((v[:-1]+v[1:])*(h/2))]


def max_location(values, grid):
    j = int(np.argmax(values))
    if j == 0 or j == len(grid)-1:
        return float(grid[j]), float(values[j])
    left, mid, right = values[j-1:j+2]
    curvature = left+right-2*mid
    move = (left-right)/(2*curvature)
    return float(grid[j]+move*grid[1]), float(mid-curvature*move**2/2)


def analyze(state, q, cfg, kernel):
    R, u, s, omega = state
    h = R[0]
    r = np.r_[0., R, R[-1]+h]
    f0, s0 = u/R, s/R
    f = np.r_[(4*f0[0]-f0[1])/3, f0, 0.]
    sig = np.r_[(4*s0[0]-s0[1])/3, s0, 0.]
    lam2 = cfg["lambda_squared"]
    tau = cfg["proper_time"]
    tau_L = tau**(-0.5)
    x, y = f*f, 2*f*f
    a = 1+y
    fp, sp = np.gradient(f,h), np.gradient(sig,h)
    fp[0] = sp[0] = 0
    grad = fp*fp+sp*sp/2
    pot = x*(1-sig)**2+sig*sig/2
    rho = omega**2*x+grad+pot
    pr, pt = omega**2*x+grad-pot, omega**2*x-grad-pot
    active = 4*omega**2*x-2*pot
    assert np.allclose(active,rho+pr+2*pt)
    def enclosed(v):
        return 4*PI*cumsum_trap(r*r*v,h)
    mass, mact = enclosed(rho), enclosed(active)
    center_shells = 4*PI*cumsum_trap(r*active,h)
    # Phi includes all outer shells and the matched Newtonian exterior to infinity.
    def per_r(m):
        return np.divide(m,r,out=np.zeros_like(m),where=r>0)
    depth = per_r(mact)+center_shells[-1]-center_shells
    grav_force = per_r(per_r(mass))+4*PI*r*pr
    force_primitive = cumsum_trap(grav_force,h)
    depth_from_pressure = mass[-1]/r[-1]+force_primitive[-1]-force_primitive
    rc, compact = max_location(per_r(mass),r)
    rz, clock = max_location(abs(depth),r)
    _, mass_only_clock = max_location(per_r(mass)+4*PI*(cumsum_trap(r*rho,h)[-1]-cumsum_trap(r*rho,h)),r)
    physical_e = mass[-1]/lam2
    physical_binding = q/lam2-physical_e
    _, _, cubic, grad_cost, tadpole, _, _ = kernel
    V, Vy, H, Hy = uniform(y,kernel)
    test_shift = 1e-4*y[0]
    displaced = uniform(y[0]+np.array([-test_shift,test_shift]),kernel)
    assert abs((displaced[0][1]-displaced[0][0])/(2*test_shift*Vy[0])-1)<3e-8
    assert np.max(y)==y[0]
    grad_norm = enclosed((4*f*fp)**2)[-1]
    primary_upper = cubic*enclosed(y**3)[-1]+grad_cost*grad_norm
    heat_integral = enclosed(H)[-1]
    heat_error = math.exp(-tau)*grad_norm/(384*PI**2)
    thresholds = cfg["thresholds"]
    geometry = []
    for N in cfg["species"]:
        mpl2 = N*tadpole/6
        factor = 2/(8*PI*mpl2*lam2)
        geometry.append({"N":N,"M_Pl_squared":mpl2,
            "max_2GM_over_r":factor*compact,"max_abs_2Phi":factor*clock,
            "max_abs_2Phi_ignoring_pressure":factor*mass_only_clock,
            "max_abs_2Phi_second_method":factor*max(abs(depth_from_pressure)),
            "weak_field_criteria_met":bool(factor*max(compact,clock)<thresholds["max_compactness_or_clock"])})
    return {"bar_Q":q,"physical_Q":q/lam2,"dr":h,"box":r[-1],
        "omega":omega,"central_barred_f":f[0],"central_barred_sigma":sig[0],
        "central_neutral_mass":math.sqrt(a[0]),"central_mass_over_cutoff":math.sqrt(a[0])/tau_L,
        "physical_E_from_rho":physical_e,"physical_binding":physical_binding,
        "primary_center_dV":V[0],"primary_center_dV_over_B":2*lam2*V[0],
        "primary_center_dV_over_local_min_tree":lam2*V[0]*a[0]/x[0],
        "primary_center_dV_dy":Vy[0],"primary_center_slope_over_tree":2*lam2*a[0]**2*Vy[0],
        "primary_center_slope_over_tree_at_actual_clamped_sigma":2*lam2*Vy[0]/(1-sig[0])**2,
        "heat_center_dV_over_B":2*lam2*H[0],"heat_center_slope_over_tree":2*lam2*a[0]**2*Hy[0],
        "neutral_primary_local_integral":enclosed(V)[-1],"neutral_primary_full_lower":0.,
        "neutral_primary_full_upper":primary_upper,"primary_full_upper_over_binding":primary_upper/physical_binding,
        "neutral_heat_full_interval":[heat_integral,heat_integral+heat_error],
        "integral_grad_y_squared":grad_norm,"extremal_r_compaction":rc,"extremal_r_abs_Phi":rz,
        "source_maximum_relative_clock_method_difference":float(max(abs(depth-depth_from_pressure))/clock),
        "geometries":geometry}


def run(cfg):
    kernels_by_order = [kernels(cfg,n) for n in cfg["quadrature_orders"]]
    fine = kernels_by_order[-1]
    tau=cfg["proper_time"]
    rows=[]
    for q in cfg["bar_charges"]:
        refinements, last = [], None
        for radius, n in cfg["radial_meshes"]:
            last=radial.solve(q,radius,n,last)
            refinements.append(analyze(last,q,cfg,fine))
        coarse_k = analyze(last,q,cfg,kernels_by_order[0])
        final = refinements[-1]
        for name in ["primary_center_dV","primary_center_dV_dy","neutral_primary_full_upper"]:
            assert math.isclose(coarse_k[name],final[name],rel_tol=2e-9)
        assert abs(refinements[2]["physical_E_from_rho"]/refinements[1]["physical_E_from_rho"]-1)<1e-7
        assert abs(final["physical_E_from_rho"]/refinements[-2]["physical_E_from_rho"]-1)<3e-5
        assert final["source_maximum_relative_clock_method_difference"]<4e-5
        assert 0<final["neutral_primary_local_integral"]<final["neutral_primary_full_upper"]
        rows.append(refinements)
    threshold=cfg["thresholds"]
    passed=[int(g["N"]) for i,g in enumerate(rows[0][-1]["geometries"])
            if all(s[-1]["geometries"][i]["weak_field_criteria_met"] and
                   s[-1]["central_mass_over_cutoff"]<threshold["max_mass_over_cutoff"] and
                   s[-1]["primary_center_dV_over_B"]<threshold["max_loop_over_bag"] and
                   s[-1]["primary_center_slope_over_tree"]<threshold["max_loop_slope_over_tree_slope"]
                   for s in rows)]
    return {"Lambda":tau**(-0.5),"T":fine[4],"line_cubic_bound_coefficient":fine[2],
            "line_gradient_bound_coefficient":fine[3],"meshes_for_each_charge":rows,
            "Ns_passing_all_listed_criteria":passed}


def same(a,b):
    if isinstance(b,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in b)
    if isinstance(b,list):
        return len(a)==len(b) and all(same(i,j) for i,j in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-7,abs_tol=2e-10)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"window_inputs.json").read_text(encoding="utf-8"))
    data=run(cfg)
    out=HERE/"window_results.json"
    if args.parse_args().check:
        assert same(data,json.loads(out.read_text(encoding="utf-8")))
    else:
        out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("PASS: fixed-charge profiles, matched one-loop potential and weak static geometry")
