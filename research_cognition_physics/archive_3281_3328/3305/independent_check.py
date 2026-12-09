"""Fixed-charge two-sided radial shooting for the full classical determinant."""
import argparse
import json
from math import asin, exp, isclose, pi, sin, sqrt
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


def potential(f, inside, smooth, bump, transition):
    s = f*f
    if not smooth:
        return (1., 0.) if inside else (s, 2*f)
    a, b = transition
    if s <= a:
        return s, 2*f
    if s >= b:
        z = s-b
        w = exp(-1/z) if z > .001 else 0.
        dw = w/(z*z) if w else 0.
        return 1+bump*w, 2*f*bump*dw
    x = (s-a)/(b-a)
    logratio = -1/x+1/(1-x)
    if abs(logratio) > 38:
        mix = float(logratio > 0)
        slope = 0.
    else:
        mix = 1/(1+exp(-logratio))
        slope = mix*(1-mix)*(1/x**2+1/(1-x)**2)/(b-a)
    return s+mix*(1-s), 2*f*(1-mix+slope*(1-s))


def local(f, p, omega, lam, W, dW):
    A = omega*omega*f*f
    v = 1+lam*W
    t = 1+2*lam*A
    h = sqrt(t/(v*v)+2*lam*p*p)
    fp = p/h
    B = fp*fp
    j = 2*omega*f*f/(v*v*h)
    # Rationalized square root remains accurate also at lambda=0.
    L = (2*(A-B-W)-lam*(4*A*B+W*W))/(v*(sqrt(t*(1-2*lam*B))+v))
    force = (t*dW/2-omega*omega*f*v)/(v**3*h)
    density = omega*j-L
    slope = (A+B)**2/2+W*(A-B)-W*W
    return fp, force, j, density, slope


def radial_rhs(r, state, omega, lam, inside, smooth, bump, transition, lapse_peak, width):
    f, p = state[:2]
    shape = exp(-(r/width)**2)
    lapse = 1+lapse_peak*shape
    dlapse = -2*r*lapse_peak*shape/width**2
    W, dW = potential(f,inside,smooth,bump,transition)
    fp, force, charge, energy, slope = local(f,p,omega/lapse,lam,W,dW)
    shell = 4*pi*r*r
    dp = force/3 if r == 0 else force-(2/r+dlapse/lapse)*p
    lagrangian = omega/lapse*charge-energy
    pressure_sum = 3*lagrangian+2*p*fp
    return np.array([fp, dp, shell*charge, shell*lapse*energy, shell*lapse*slope,
                     shell*pressure_sum, shell*shape*energy])


def integrate(r0, r1, state, steps, params, trajectory):
    h = (r1-r0)/steps
    for i in range(steps):
        r = r0+i*h
        if trajectory is not None:
            trajectory.append((r,*state[:2],params[2]))
        a = radial_rhs(r, state, *params)
        b = radial_rhs(r+h/2, state+h*a/2, *params)
        c = radial_rhs(r+h/2, state+h*b/2, *params)
        d = radial_rhs(r+h, state+h*c, *params)
        state = state+h*(a+2*b+2*c+d)/6
    return state


def shoot(values, charge, lam, smooth, bump, cfg, steps, trace=False, lapse_peak=0.):
    f0, radius, omega, tail_factor = values
    kappa = sqrt(1-omega*omega)
    outer = radius+cfg["outer_decay_lengths"]/kappa
    tail_f = tail_factor*radius/outer*exp(-cfg["outer_decay_lengths"])
    tail_fp = -(kappa+1/outer)*tail_f
    tail_p = tail_fp*sqrt((1+2*lam*(omega*tail_f)**2)/(1-2*lam*tail_fp**2))/(1+lam*tail_f**2)
    profile = [] if trace else None
    transition = cfg["smooth_transition_in_f_squared"]
    outer_input = np.array([tail_f,tail_p,0.,0.,0.,0.,0.])
    inner_input = np.array([f0,0.,0.,0.,0.,0.,0.])
    extras = (smooth,bump,transition,lapse_peak,cfg["lapse_width"])
    inner = integrate(0, radius, inner_input, steps,(omega,lam,True,*extras),profile)
    outer_back = integrate(outer,radius,outer_input,steps,(omega,lam,False,*extras),profile)
    norm_tail = 4*pi*outer**2*tail_f**2/(2*kappa)
    gradient_tail = 4*pi*outer**2*tail_f**2*(kappa/2+1/outer)
    q = inner[2]-outer_back[2]+2*omega*norm_tail
    energy = inner[3]-outer_back[3]+(1+omega**2)*norm_tail+gradient_tail
    residual = np.array([inner[0]-1,outer_back[0]-1,inner[1]-outer_back[1],q/charge-1])
    data = {"omega": omega, "f_center": f0, "crossing_radius": radius, "energy": energy,
            "charge": q, "max_matching_residual": max(abs(residual)),
            "fixed_Q_lambda_slope_integral_at_zero": inner[4]-outer_back[4],
            "integrated_proper_pressure_trace": inner[5]-outer_back[5]+3*(omega**2-1)*norm_tail-gradient_tail,
            "lapse_derivative_density_integral": inner[6]-outer_back[6]}
    if trace:
        factors = []
        for r, f, p, inside in profile:
            w = omega/(1+lapse_peak*exp(-(r/cfg["lapse_width"])**2))
            W,dW = potential(f,inside,smooth,bump,transition)
            fp = local(f,p,w,lam,W,dW)[0]
            factors.append([2*lam*(w*f)**2,2*lam*fp**2,lam*W])
        data["sampled_max_temporal_radial_potential_loads"] = np.max(factors,axis=0).tolist()
        data["outer_f"] = tail_f
    return residual, data


def solve(cfg, charge, lam, omega_guess, steps, smooth=False, bump=0., seed=None,lapse_peak=0.):
    rad = (pi-asin(omega_guess))/omega_guess
    x = np.array([rad,rad,omega_guess,1.]) if seed is None else np.asarray(seed).copy()
    for it in range(12):
        residual, _ = shoot(x,charge,lam,smooth,bump,cfg,steps,lapse_peak=lapse_peak)
        if np.max(abs(residual)) < 2e-10:
            _, data = shoot(x,charge,lam,smooth,bump,cfg,steps,True,lapse_peak)
            data["newton_iterations"] = it
            if lam:
                del data["fixed_Q_lambda_slope_integral_at_zero"]
            return x,data
        cols = []
        for k in range(4):
            h = 2e-6*max(1,abs(x[k]))
            y = x.copy()
            y[k] += h
            res_y,_ = shoot(y,charge,lam,smooth,bump,cfg,steps,lapse_peak=lapse_peak)
            cols.append((res_y-residual)/h)
        x -= np.linalg.solve(np.array(cols).T,residual)
    raise ValueError("Fixed-charge shooting failed to converge")


def analyze(cfg):
    rows = []
    lams = cfg["inverse_Vb"]
    for mult, freq in enumerate(cfg["initial_guesses_omega"], start=1):
        charge = mult*cfg["initial_Q"]
        values, points = None, []
        for lam in lams:
            values, row = solve(cfg,charge,lam,freq,cfg["rk_steps_per_piece"],seed=values)
            points.append(row)
        h = lams[1]
        assert lams[2] == 2*h
        e0, e1, e2 = [p["energy"] for p in points[:3]]
        slope = (4*e1-e2-3*e0)/(2*h)
        exact = points[0]["fixed_Q_lambda_slope_integral_at_zero"]
        assert abs(slope/exact-1) < 2e-4
        _, fine = solve(cfg,charge,0.,freq,cfg["fine_steps_per_piece"])
        lam = cfg["lapse_inverse_Vb"]
        step = cfg["lapse_amplitude_step"]
        ref, flat = solve(cfg,charge,lam,freq,cfg["fine_steps_per_piece"])
        moving = [solve(cfg,charge,lam,freq,cfg["fine_steps_per_piece"],seed=ref,lapse_peak=s)[1]
                  for s in (-step, step)]
        d_lapse = (moving[1]["energy"]-moving[0]["energy"])/(2*step)
        assert abs(flat["lapse_derivative_density_integral"]-d_lapse) < .015
        assert abs(flat["integrated_proper_pressure_trace"]) < .003
        rows.append({"Q":charge,"solutions":points,"forward_extrapolated_slope":slope,
                     "zero_energy_fine_mesh":fine["energy"],"zero_slope_fine_mesh":fine["fixed_Q_lambda_slope_integral_at_zero"],
                     "local_lapse": {"on_shell_energy_derivative":d_lapse,
                     "energy_density_integral":flat["lapse_derivative_density_integral"],
                     "flat_integrated_pressure_trace":flat["integrated_proper_pressure_trace"],
                     "fixed_Q_energies_minus_and_plus":[r["energy"] for r in moving]}})
    smooth_rows = []
    for mult, freq in enumerate(cfg["initial_guesses_omega"],start=1):
        q=mult*cfg["initial_Q"]
        base, r0 = solve(cfg,q,0.,freq,cfg["fine_steps_per_piece"],smooth=True)
        _, r1 = solve(cfg,q,0.,freq,cfg["fine_steps_per_piece"],smooth=True,
                      bump=cfg["smooth_deformation_strength"],seed=base)
        smooth_rows.append({"Q":q,"base_energy":r0["energy"],"deformed_energy":r1["energy"],
                            "base_omega":r0["omega"],"deformed_omega":r1["omega"]})
    net = [2*rows[0]["solutions"][i]["energy"]-rows[1]["solutions"][i]["energy"] for i in range(len(lams))]
    return {
        "fixed_Q_kink_solutions":rows, "fusion_released_energy_by_inverse_Vb":dict(zip(map(str,lams),net)),
        "fusion_slope_from_relaxed_energy_differences":2*rows[0]["forward_extrapolated_slope"]-rows[1]["forward_extrapolated_slope"],
        "fusion_slope_from_on_shell_integral":2*rows[0]["zero_slope_fine_mesh"]-rows[1]["zero_slope_fine_mesh"],
        "smooth_potentials_with_identical_vacuum_vertices":smooth_rows,
        "smooth_fusion_release_base":2*smooth_rows[0]["base_energy"]-smooth_rows[1]["base_energy"],
        "smooth_fusion_release_deformed":2*smooth_rows[0]["deformed_energy"]-smooth_rows[1]["deformed_energy"],
    }


def matches(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    return isclose(a,b,rel_tol=2e-7,abs_tol=2e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    ans = analyze(cfg)
    dest = HERE/"independent_results.json"
    if args.check:
        assert matches(ans,json.loads(dest.read_text(encoding="utf8")))
    else:
        dest.write_text(json.dumps(ans,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("PASS: both fixed charges, relaxed determinant slope and smooth-potential contrast")
