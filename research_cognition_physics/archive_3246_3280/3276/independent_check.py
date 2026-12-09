"""Independent finite-frequency strained vertex from the occupied density matrix."""
import argparse
import importlib.util
import json
from math import asin, exp, isclose, log, pi
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent
source = importlib.util.spec_from_file_location("causal_wilson", HERE.parent/"3272"/"check.py")
causal = importlib.util.module_from_spec(source)
sys.dont_write_bytecode = True
source.loader.exec_module(causal)


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def state(k, axes, onsite, hopping, wilson):
    mass = onsite - sum(wilson[i]*np.cos(v) for i, v in zip(axes, k))
    momenta = [hopping[i]*np.sin(v) for i, v in zip(axes, k)]
    energy = np.sqrt(mass**2 + sum(v*v for v in momenta))
    h = causal.mat_scale(mass, causal.BETA)
    for i, v in zip(axes, momenta):
        h = h + causal.mat_scale(v, causal.ALPHA[i])
    return h, energy, (causal.I4-causal.mat_scale(1/energy, h))/2


def link(k, axis, hopping, wilson):
    return -(causal.mat_scale(hopping[axis]*np.cos(k), causal.ALPHA[axis]) +
             causal.mat_scale(wilson[axis]*np.sin(k), causal.BETA))


def kernel(order, params, e, axis, w, c):
    m, t, r, beta = params
    stretch = exp(-beta*e)
    hopping = (t, t, t*stretch)
    wilson = (r, r, r*stretch)
    axes = ((axis+1) % 3, (axis+2) % 3, axis)
    q = 2*asin(w/(2*c))
    u, weights = leggauss(order)
    knots, weights = (u+1)*pi/2, weights/2
    x, y = knots[:, None], knots[None, :]
    measure = weights[:, None]*weights[None, :]
    va = link(x, axes[0], hopping, wilson)
    vb = link(y, axes[1], hopping, wilson)
    summed = 0j
    for z, wz in zip(np.r_[-knots, knots], np.tile(weights/2, 2)):
        plus = state((x,y,z+q/2), axes, m+3*r, hopping, wilson)
        minus = state((x,y,z-q/2), axes, m+3*r, hopping, wilson)
        forward = causal.first_order(plus, minus, va, w)
        backward = causal.first_order(minus, plus, vb, w)
        d = causal.trace_product(causal.readout(plus, 2*w), va@backward - forward@vb)
        d += causal.trace_product(causal.readout(minus, 2*w), vb@forward - backward@va)
        summed += wz*np.sum(measure*d)
    assert abs(summed.imag) < 2.e-12
    return float(summed.real)


def central(order, params, w, c, h, omega_slope=0., speed_slope=0.):
    records = []
    for e in (-h, h):
        w_shift = w + e*omega_slope/2
        kz = kernel(order, params, e, 2, w_shift, c*exp(speed_slope*e))
        kx = kernel(order, params, e, 0, w_shift, c)
        records.append({"strain": e, "K_z": kz, "K_x": kx, "log_intensity_ratio": 2*log(abs(kz/kx))})
    derivative = (records[1]["log_intensity_ratio"]-records[0]["log_intensity_ratio"])/(2*h)
    return {"secant_log_intensity_ratio": derivative, "endpoints": records}


def calc():
    data = read("independent_inputs.json")
    base = read(data["band_input"])
    m, c = base["mass_rest_gap_half"], base["photon_speed"]
    t, r = read(data["band_result"])["calibrated_hopping_and_wilson"]
    beta = read(data["strain_input"])["axial_log_bond_decay_per_strain"]
    params = (m, t, r, beta)
    pole = read(data["collective_and_strain"])["quadrature"]["40"]["modes"]["rest"]
    w = pole["omega"]/2
    orders = data["axial_quadrature_orders"]
    steps = data["central_strain_steps"]
    runs = {str(n): central(n, params, w, c, steps[0]) for n in orders}
    fine = orders[-1]
    assert abs(runs[str(fine)]["secant_log_intensity_ratio"]-
               runs[str(orders[-2])]["secant_log_intensity_ratio"]) < 2.e-5
    zero_z = kernel(fine, params, 0., 2, w, c)
    zero_x = kernel(fine, params, 0., 0, w, c)
    assert abs(zero_z-zero_x) < 2.e-13
    assert abs(zero_z-0.005062858874) < 2.e-10
    half_step = central(fine, params, w, c, steps[-1])
    common_shift = central(fine, params, w, c, steps[-1], omega_slope=pole["omega_strain_comoving"])
    soft = central(fine, params, data["soft_frequency_fraction"]*w, c, steps[-1])
    anisotropic = central(fine, params, w, c, steps[-1], speed_slope=1.)
    richardson = (4*half_step["secant_log_intensity_ratio"]-
                  runs[str(fine)]["secant_log_intensity_ratio"])/3
    assert abs(half_step["secant_log_intensity_ratio"]-
               common_shift["secant_log_intensity_ratio"]) < 2.e-5
    return {"zero_strain_K_per_axis": {"z":zero_z, "x":zero_x},
            "fixed_omega_by_order": runs, "fixed_omega_half_step": half_step,
            "extrapolated_zero_strain_D": richardson,
            "common_pole_slope_included": common_shift,
            "one_tenth_frequency": soft,
            "speed_anisotropy_counterexample": anisotropic,
            "field_normalization_only_extra_D_for_unit_physical_potentials": -2.}


def matches(a,b):
    if isinstance(a, dict):
        return (isinstance(b, dict) and a.keys()==b.keys()
                and all(matches(value,b[key]) for key,value in a.items()))
    if isinstance(a, list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    return isclose(a, b, rel_tol=1.e-8, abs_tol=1.e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = calc()
    path = HERE/"independent_results.json"
    if args.check:
        assert matches(results, read(path.name)), "3276 independent results differ"
        print("3276 causal density-matrix directional strain contrast verified")
    else:
        path.write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")
