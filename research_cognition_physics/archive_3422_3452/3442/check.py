"""Number-conserving onsite pair exchange on the two-spin, four-orbital half-filled lattice."""
import argparse
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def orbital(k, angle):
    a, b = math.cos(angle), math.sin(angle)
    f = 2*(a*np.sin(k)-b*np.sin(3*k))
    v = 2*(a*np.cos(k)-3*b*np.cos(3*k))
    acceleration = 2*(-a*np.sin(k)+9*b*np.sin(3*k))
    mixer = -2*(b*np.sin(k)+a*np.sin(3*k))
    return f, v, acceleration, mixer


def axes_total(arr):
    x, y, z = np.ix_(arr,arr,arr)
    return x+y+z


def solve_gap(g, bare):
    def difference(x):
        return sum(np.mean(1/np.sqrt(w+x)) for w in bare)-1/g
    if difference(0) <= 0:
        return 0.
    lo, hi = 0., (4*g)**2
    for _ in range(52):
        mid = (lo+hi)/2
        if difference(mid)>0:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def twisted_energy(q, x, k, angle, masses):
    f = orbital(k,angle)[0]
    plus = orbital(k+q/2,angle)[0]
    minus = orbital(k-q/2,angle)[0]
    even = (plus+minus)/2
    odd = (plus-minus)/2
    transverse = f[None,:,None]**2+f[None,None,:]**2
    shift = 2*(abs(odd)*np.sqrt(even**2+x))[:,None,None]
    base = (even**2+odd**2)[:,None,None] + transverse + x
    return -sum(np.mean(np.sqrt(m*m+base+shift)+np.sqrt(m*m+base-shift)) for m in masses)


def normal_boundary_curvature(size, material):
    k = 2*math.pi*np.arange(size)/size
    f, v, a, _ = orbital(k,material["angle"])
    kinetic = axes_total(f**2)
    one = (v*v+f*a)[:,None,None]
    two = (f*v)[:,None,None]**2
    return -2*sum(np.mean(one/np.sqrt(m*m+kinetic)-two/(m*m+kinetic)**1.5) for m in material["masses"])


def run_grid(size, cfg, material):
    k = np.pi*((np.arange(size)+.5)/size-.5)
    angle, masses = material["angle"],material["masses"]
    f, v, _, mixer = orbital(k,angle)
    bare = [axes_total(f*f)+m*m for m in masses]
    vx = v[:,None,None]**2
    gc = 1/sum(np.mean(w**-.5) for w in bare)
    quartic = sum(np.mean(w**-1.5) for w in bare)/4
    gradient = sum(np.mean(vx*w**-1.5) for w in bare)/4
    M = 2*material["magnetic"]
    vortex_ratio = M*quartic/(2*gradient**2)
    mixer_piece = axes_total(f*mixer)
    dmoverm = (math.cos(angle)-math.sin(angle))/(math.cos(angle)+math.sin(angle))
    da = sum(np.mean((m*m*dmoverm+mixer_piece)/w**1.5) for m,w in zip(masses,bare))
    uniform_spring = 2*material["stiffness_per_site"]
    states = []
    for ratio in cfg["coupling_ratios"]:
        g = ratio*gc
        x = solve_gap(g,bare)
        energies = [np.sqrt(w+x) for w in bare]
        cond = x/g-2*x*sum(np.mean(1/(ep+np.sqrt(w))) for ep,w in zip(energies,bare))
        rho = x*sum(np.mean(vx/ep**3) for ep in energies)/2
        row = {"G_over_Gc":ratio,"G":g,"gap":math.sqrt(x),"condensation_energy":cond,
               "lowest_single_particle_energy":math.hypot(min(masses),math.sqrt(x)),
               "phase_stiffness":rho,"transverse_A_kernel":4*rho,
               "two_particle_bright_dark_splitting":4*g}
        if x:
            row["leading_GL_penetration_length"] = math.sqrt(M/(8*gradient*x))
            row["leading_GL_coherence_length"] = math.sqrt(gradient/(2*quartic*x))
        if ratio == cfg["finite_twist_ratio"]:
            zero = twisted_energy(0,x,k,angle,masses)
            curves = []
            for q in cfg["twist_probe"]:
                estimate = 2*(twisted_energy(q,x,k,angle,masses)-zero)/q**2
                curves.append([q,estimate])
            assert abs(curves[0][1]/rho-1) < 5.e-5
            row["finite_twist_secant_at_fixed_gap"] = curves
            fluxes = []
            for frac in cfg["flux_over_pi"]:
                flux = math.pi*frac
                winding = round(flux/math.pi)
                q = (2*math.pi*winding-2*flux)/cfg["axial_length"]
                fluxes.append({"flux_over_pi":frac,"winding":winding,"phase_gradient":q,
                               "axial_current_per_area_per_replica_leading":2*rho*q})
            row["annulus"] = fluxes
        states.append(row)
    return {"mesh":size,"G_c":gc,"coeff_abs_delta_fourth":quartic,"pair_temporal":quartic,
            "pair_gradient":gradient,"pair_speed_squared":gradient/quartic,
            "common_original_speed_squared":material["squared_matter_speed"],
            "magnetic_per_spin_pair":M,"electric_per_spin_pair":2*material["electric"],
            "critical_BPS_ratio":vortex_ratio,"critical_GL_kappa":math.sqrt(vortex_ratio/2),
            "magnetic_needed_for_BPS_fixed_pair_parameters":2*gradient**2/quartic,
            "extra_uniform_angle":{"mass_term_angle_derivative":da,
                "spring_per_replica":uniform_spring,"mixer_angle_shift_per_gap_squared":-da/uniform_spring,
                "relaxed_uniform_quartic":quartic-da**2/(2*uniform_spring)},"states":states}


def rectangle_certificate(cfg):
    # Reuse the signed interval operations, rational sine nodes and analytic-strip quadrature.
    old = runpy.run_path(str(HERE/cfg["enclosure_grid"]))
    interval = old["I"]
    grid = old["Grid"]()
    slope = interval(*old["SBOX"])
    gain = interval(*old["DBOX"])
    t = grid.t
    one, three, four = [interval(a) for a in (1.,3.,4.)]
    cos_squared = (one+slope*slope).reciprocal()
    arm = one+-(slope*(three+-(four*t)))
    kinetic = four*t*arm*arm*cos_squared
    derivative = one+-(three*slope*(one+-(four*t)))
    v_squared = four*(one+-t)*derivative*derivative*cos_squared
    total = kinetic.axis(0)+kinetic.axis(1)+kinetic.axis(2)
    b, Z, chi = [interval(0.) for _ in range(3)]
    rational_scale = old["OLD"]["SCALE"]
    for m in old["OLD"]["masses_squared"]():
        coefficient = interval(m.lo/rational_scale,m.hi/rational_scale)
        mass_squared = coefficient*gain*gain*(one+slope)*(one+slope)*cos_squared
        w = total+mass_squared
        ie = w.sqrt().reciprocal()
        quartic = interval(.25)*ie*w.reciprocal()
        b += grid.integral(quartic,100.)
        Z += grid.integral(quartic*v_squared.axis(0),1000.)
        chi += grid.integral(ie,100.)
    magnetic = json.loads((HERE/cfg["enclosed_magnetic"]).read_text(encoding="utf8"))
    single_spin = interval(*magnetic["bounded_continuum"]["flat_M"])
    ratio = single_spin*b*(Z*Z).reciprocal()
    assert ratio.hi < 1
    return {"tan_angle":list(old["SBOX"]),"D":list(old["DBOX"]),"G_c":chi.reciprocal().as_list(),
            "quartic":b.as_list(),"gradient":Z.as_list(),"BPS_ratio":ratio.as_list()}


def calculate(cfg):
    material = json.loads((HERE/cfg["material"]).read_text(encoding="utf8"))[-1]["root"]
    return {"grids":[run_grid(n,cfg,material) for n in cfg["meshes"]],
            "full_working_rectangle":rectangle_certificate(cfg),
            "normal_finite_periodic_A_curvature":[[n,normal_boundary_curvature(n,material)]
                                                   for n in cfg["normal_periodic_side_lengths"]]}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2.e-7,abs_tol=1.e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data = calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    target = HERE/"results.json"
    if parser.parse_args().check:
        assert same(data,json.loads(target.read_text(encoding="utf8")))
        print("3442 four-orbital pair threshold, stiffness, flux and magnetic comparison verified")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
