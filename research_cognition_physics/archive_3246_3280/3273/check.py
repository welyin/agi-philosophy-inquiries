"""Strain spectroscopy and longitudinal reaction of the large-N Wilson bound mode."""
from pathlib import Path
import argparse
import json
from math import pi, sin, cos, sqrt, isclose

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def grid(order):
    nodes, weights = leggauss(order)
    nodes = (nodes + 1) * (pi / 2)
    measure = weights[:, None, None] * weights[None, :, None] * weights[None, None, :] / 8
    return (nodes[:, None, None], nodes[None, :, None], nodes[None, None, :]), measure


def periodic_grid(side):
    # Even transfer index allows integer center k in k +/- q/2. Axial reflection
    # interchanges the sectors along q. Face and center coordinates count once.
    assert side % 2 == 0
    nodes = 2*pi * np.arange(side//2 + 1)/side
    weights = np.full(len(nodes), 2./side)
    weights[[0, -1]] = 1./side
    measure = weights[:, None, None] * weights[None, :, None] * weights[None, None, :]
    return (nodes[:, None, None], nodes[None, :, None], nodes[None, None, :]), measure


def spectrum(mesh, params, axis, momentum, strain):
    coords, measure = mesh
    m, t, r, beta = params
    axial = np.exp(-beta * strain)
    hopping = (t, t, t * axial)
    wilson = (r, r, r * axial)

    def sector(sign):
        k = tuple(v + (sign * momentum / 2 if j == axis else 0)
                  for j, v in enumerate(coords))
        mass = m + 3 * r - sum(a * np.cos(v) for a, v in zip(wilson, k))
        d = tuple(a * np.sin(v) for a, v in zip(hopping, k)) + (mass,)
        return d, np.sqrt(sum(a*a for a in d))

    minus, em = sector(-1)
    plus, ep = sector(1)
    pair = em + ep
    overlap = 1 + sum(a*b for a, b in zip(minus, plus)) / (em*ep)
    return measure * (2 * pair * overlap), pair*pair


def bubble(spec, squared):
    weight, energy2 = spec
    return np.sum(weight / (energy2 - squared))


def pole(spec, coupling, lower_band_edge):
    lo, hi = 0., 4 * lower_band_edge**2 * (1 - 1.e-10)
    target = 1 / coupling
    assert bubble(spec, lo) < target < bubble(spec, hi)
    for _ in range(52):
        mid = (lo + hi) / 2
        if bubble(spec, mid) < target:
            lo = mid
        else:
            hi = mid
    return sqrt((lo + hi) / 2)


def bench(order, params, inputs, target):
    mesh = grid(order)
    m, t, r, beta = params
    step = 1.e-18
    de = inputs["finite_strain_half_step"]
    static = bubble(spectrum(mesh, params, 2, 0., 0.), 0.)
    static_slope = bubble(spectrum(mesh, params, 2, 0., 1j*step), 0.).imag / step
    coupling = 1/static - 1/target
    measured = inputs["inverse_uniform_static_susceptibility_strain_slope_per_site"]
    uprime = -static_slope/static**2 - measured
    q = pi*inputs["held_out_axial_q_over_pi"]
    support = inputs["support"]
    length = support["reference_length"]
    area = support["reference_cross_section"]
    occupation = support["added_bound_quanta"]
    mechanical_mass = support["effective_mass"]
    freq = support["angular_frequency"]
    duration = support["release_duration"]
    rows = {}
    for label, axis, momentum in (("rest", 2, 0.), ("parallel", 2, q), ("transverse", 0, q)):
        spec = spectrum(mesh, params, axis, momentum, 0.)
        omega = pole(spec, coupling, m)
        s = omega**2
        weight, energy2 = spec
        chi_s = np.sum(weight/(energy2-s)**2)
        chi_e = bubble(spectrum(mesh, params, axis, momentum, 1j*step), s).imag / step
        chi_q = bubble(spectrum(mesh, params, axis, momentum + 1j*step, 0.), s).imag / step
        u_sensitivity = -1 / (coupling**2 * 2 * omega * chi_s)
        slope = -chi_e/(2*omega*chi_s) + uprime*u_sensitivity
        metric = -momentum * chi_q/(2*omega*chi_s) if axis == 2 else 0.

        def strained_line(e, fixed_lab_wavevector):
            reduced = momentum * (1 + e) if fixed_lab_wavevector and axis == 2 else momentum
            lower = m + r*(1 - np.exp(-beta*e))
            return pole(spectrum(mesh, params, axis, reduced, e), coupling + uprime*e, lower)

        for lab in (False, True):
            secant = (strained_line(de, lab) - strained_line(-de, lab))/(2*de)
            assert abs(secant - slope - (metric if lab else 0.)) < 2.e-6
        force = -occupation*slope/length
        impulse = force*sin(freq*duration)/freq
        displacement = force*(1-cos(freq*duration))/(mechanical_mass*freq**2)
        assert abs(displacement/length) < 1.e-5
        rows[label] = {
            "omega": omega, "chi_squared_frequency_derivative": chi_s,
            "chi_strain_partial_on_pole": chi_e, "omega_U_derivative": u_sensitivity,
            "omega_strain_comoving": slope, "metric_addition_fixed_lab_q": metric,
            "omega_strain_fixed_lab_q": slope+metric,
            "alternative_omega_strain_comoving":
                slope + u_sensitivity * inputs["alternative_U_strain_slope_increment"],
            "material_force_on_extension": force, "outward_pressure": force/area,
            "momentum_after_release": impulse, "extension_after_release": displacement}
    direction_difference = rows["parallel"]["omega_strain_comoving"] - rows["transverse"]["omega_strain_comoving"]
    alt_difference = rows["parallel"]["alternative_omega_strain_comoving"] - rows["transverse"]["alternative_omega_strain_comoving"]
    assert abs(direction_difference - alt_difference) < 1.e-12
    assert abs(rows["parallel"]["omega"] - rows["transverse"]["omega"]) < 1.e-12
    return {"bare_static": static, "bare_static_strain_derivative": static_slope,
            "U": coupling, "U_strain_derivative": uprime,
            "parallel_minus_transverse_strain_slope": direction_difference,
            "modes": rows}


def calc():
    inputs = load("inputs.json")
    m = load(inputs["band_inputs"])["mass_rest_gap_half"]
    t, r = load(inputs["band_results"])["calibrated_hopping_and_wilson"]
    target = load(inputs["reference_calibration"])["static_susceptibility"]
    params = (m, t, r, inputs["axial_log_bond_decay_per_strain"])
    orders = inputs["quadrature_orders"]
    rows = {str(n): bench(n, params, inputs, target) for n in orders}
    for key in ("rest", "parallel", "transverse"):
        fine, prev = (rows[str(n)]["modes"][key] for n in orders[-2:][::-1])
        assert abs(fine["omega_strain_comoving"] - prev["omega_strain_comoving"]) < 2.e-8
    best = rows[str(orders[-1])]
    support = inputs["support"]
    side = support["reference_length"]
    assert support["reference_cross_section"] == side**2
    q = pi*inputs["held_out_axial_q_over_pi"]
    half_label = side*q/(4*pi)
    assert abs(half_label-round(half_label)) < 1.e-12
    mesh = periodic_grid(side)
    de = inputs["finite_strain_half_step"]
    finite = {}
    for label, axis in (("parallel", 2), ("transverse", 0)):
        def finite_line(e):
            lower = m + r*(1 - np.exp(-params[3]*e))
            return pole(spectrum(mesh, params, axis, q, e),
                        best["U"] + e*best["U_strain_derivative"], lower)
        secant = (finite_line(de) - finite_line(-de))/(2*de)
        assert abs(secant - best["modes"][label]["omega_strain_comoving"]) < 2.e-6
        finite[label] = {"omega": finite_line(0.), "central_strain_secant": secant}
    return {"quadrature": rows, "periodic_support_box_fixed_bulk_couplings": finite}


def compare(recomputed, saved):
    if isinstance(recomputed, dict):
        return (isinstance(saved, dict) and recomputed.keys() == saved.keys()
                and all(compare(value, saved[k]) for k, value in recomputed.items()))
    return isclose(recomputed, saved, rel_tol=5.e-9, abs_tol=5.e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = calc()
    if args.check:
        assert compare(results, load("results.json")), "strain response differs from saved results"
        print("3273 strain, on-pole derivatives, metric, calibration and reciprocal kick verified")
    else:
        (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
