"""Weak-binding expansion of a Wilson-band electron and hole in the induced Coulomb regime."""
from pathlib import Path
import argparse
import json
from math import exp, isclose, pi, sin, sqrt

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.polynomial.laguerre import laggauss

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf-8"))


def static_charge_stiffness(korder, q, m, t, r):
    # tr(P_- P_+) with both time orderings, kept stable at small q by |n+-n-|^2.
    u, w = leggauss(korder)
    k = (1+u)*pi/2
    x,y,z = k[:,None,None], k[None,:,None], k[None,None,:]
    weight = w[:,None,None]*w[None,:,None]*w[None,None,:]/8
    def states(shift):
        args = (x,y,z+shift)
        mass = m+2*r*sum(np.sin(v/2)**2 for v in args)
        vec = tuple(t*np.sin(v) for v in args)+(mass,)
        energy = np.sqrt(sum(d*d for d in vec))
        return tuple(d/energy for d in vec), energy
    plus, ep = states(q/2)
    minus, em = states(-q/2)
    separation = sum((a-b)**2 for a,b in zip(plus,minus))
    return float(np.sum(weight*separation/(ep+em)))/(2*sin(q/2))**2


def radial(level, order):
    # x = radius/a_B. Write R_n0=P_n(x) exp[-x/n] / a_B^(3/2).
    nodes, weights = laggauss(order)
    x = level*nodes/2
    measure = weights*level/2
    if level == 1:
        poly = np.full_like(x, 2.)
        grad_poly = np.zeros_like(x)
    elif level == 2:
        poly = (2-x)/(2*sqrt(2))
        grad_poly = np.full_like(x, -1/(2*sqrt(2)))
    else:
        raise ValueError("Only the 1s and 2s radial tests are registered")
    norm = np.sum(measure*x*x*poly**2)
    mean = np.sum(measure*x**3*poly**2)/norm
    kinetic = np.sum(measure*x*x*(grad_poly-poly/level)**2)/norm
    potential = -2*np.sum(measure*x*poly**2)/norm
    assert isclose(norm, 1., abs_tol=3.e-12)
    assert isclose(kinetic+potential, -1/level**2, abs_tol=3.e-12)
    assert isclose(2*kinetic, -potential, abs_tol=3.e-12)
    return {"norm": float(norm), "mean_radius_in_bohr": float(mean),
            "kinetic_in_rydberg": float(kinetic), "potential_in_rydberg": float(potential)}


def calc():
    inp = read("inputs.json")
    assert inp["local_attraction_U"] == inp["bare_Maxwell_stiffness"] == 0
    m = read(inp["charged_band_input"])["mass_rest_gap_half"]
    t,r = read(inp["charged_band_fit"])["calibrated_hopping_and_wilson"]
    gauge = read(inp["induced_gauge_stiffness"])
    kappa = gauge["convergence"][inp["induced_gauge_order"]]["electric"]
    speed = gauge["soft_speed"]
    single_mass = m/(t*t + m*r)
    mu = single_mass/2
    moments = {str(n): radial(n, inp["radial_quadrature_order"]) for n in (1,2)}
    records = {}
    for flavors in inp["flavor_counts"]:
        g = 1/(4*pi*flavors*kappa)
        a = 1/(mu*g)
        rydberg = mu*g*g/2
        k = 1/a
        # Rationalized single-particle kinetic energy from the full axial spectrum.
        shift = 2*r*sin(k/2)**2
        delta = t*t*sin(k)**2 + shift*(2*m+shift)
        kinetic = delta/(sqrt(m*m+delta)+m)
        kappas = [static_charge_stiffness(order, k, m,t,r) for order in inp["static_charge_kernel_orders"]]
        assert abs(kappas[-2]-kappas[-1]) < 1.e-8
        assert abs(kappas[-1]/kappa-1) < 2.e-5
        modes = {}
        for n in (1,2):
            modes[f"{n}s"] = {
                "binding_below_separately_dressed_threshold": rydberg/n**2,
                "mean_separation_in_cells": a*moments[str(n)]["mean_radius_in_bohr"],
                "contact_probability_density": 1/(pi*a**3*n**3),
                "Gamma4_weight_free_short_distance_matching": 2/(pi*a**3*n**3)}
        records[str(flavors)] = {
            "coulomb_strength": g, "bohr_length_in_cells": a, "inverse_bohr_length": k,
            "relative_velocity_over_photon_speed": g/speed,
            "one_body_axial_kinetic_over_parabolic_at_bohr_k": kinetic/(k*k/(2*single_mass)),
            "static_stiffness_at_bohr_k": kappas[-1],
            "static_stiffness_at_bohr_k_over_soft": kappas[-1]/kappa,
            "one_s_two_s_separation": 3*rydberg/4, "levels": modes}
    shells = {str(s): pi*pi/s**2-1/(2*s) for s in inp["exterior_shell_starts_over_bohr_radius"]}
    assert max(shells.values()) < 0
    screening = {str(l): {"trial_energy_in_rydberg": 1-8/(2+1/l)**2,
                          "excludes_negative_spectrum_by_Hardy": bool(l <= exp(1)/8)}
                 for l in inp["test_screening_lengths_over_bohr_radius"]}
    return {"electric_stiffness_per_flavor":kappa, "soft_photon_speed":speed,
            "single_band_mass":single_mass, "reduced_mass":mu, "radial_moments":moments,
            "flavor_counts": records, "conditional_shell_upper_bounds_in_rydberg":shells,
            "independent_Yukawa_controls":screening}


def matches(a, b):
    if isinstance(a, dict):
        return (isinstance(b, dict) and a.keys()==b.keys()
                and all(matches(v,b[k]) for k,v in a.items()))
    if isinstance(a, bool):
        return a is b
    return isclose(a,b,rel_tol=3.e-9,abs_tol=2.e-14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calc()
    path = HERE/"results.json"
    if args.check:
        assert matches(result, read(path.name))
        print("3278 induced Coulomb binding, band and charge kernel, radial and screening controls verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n", encoding="utf-8")
