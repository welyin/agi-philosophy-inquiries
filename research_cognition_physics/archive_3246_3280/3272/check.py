"""Per-site, per-flavor causal two-photon response of the occupied Wilson doublet."""
import argparse
import json
from math import asin, pi, sqrt
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
I4 = np.eye(4)
PAULI = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
ALPHA = [np.kron(PAULI[0], s) for s in PAULI]
BETA = np.kron(PAULI[2], np.eye(2))
O = -np.kron(PAULI[1], np.eye(2))


def mat_scale(x, matrix):
    return np.asarray(x)[..., None, None] * matrix


def band(k, params):
    m, t, r = params
    mass = m + r * sum(1 - np.cos(a) for a in k)
    vec = [t * np.sin(a) for a in k]
    energy = np.sqrt(mass**2 + sum(d*d for d in vec))
    h = mat_scale(mass, BETA) + sum(mat_scale(d, g) for d, g in zip(vec, ALPHA))
    occupied = (I4 - mat_scale(1/energy, h))/2
    return h, energy, occupied


def current(k, pol, params):
    _, t, r = params
    return -sum(pol[i] * (mat_scale(t*np.cos(k[i]), ALPHA[i])
                          + mat_scale(r*np.sin(k[i]), BETA)) for i in range(2))


def curvature(k, i, params):
    _, t, r = params
    return mat_scale(-t*np.sin(k[i]), ALPHA[i]) + mat_scale(r*np.cos(k[i]), BETA)


def first_order(out, inc, vertex, w):
    _, ea, pa = out
    _, eb, pb = inc
    gap = ea + eb
    return (mat_scale(1/(w-gap), (I4-pa) @ vertex @ pb)
            - mat_scale(1/(w+gap), pa @ vertex @ (I4-pb)))


def readout(state, w):
    # Adjoint outer Liouville resolvent at equal momentum; {O,h}=0.
    h, energy, _ = state
    return mat_scale(1/(w*w - 4*energy**2), (w*I4 - 2*h) @ O)


def trace_product(a, b):
    return np.einsum("...ij,...ji->...", a, b)


def full_axis(n):
    nodes, weights = leggauss(n)
    k = (nodes+1)*pi/2
    return np.r_[-k, k], np.tile(weights/4, 2)


def kernel(n, w, q, pol1, pol2, params):
    k, weights = full_axis(n)
    x, y = k[:, None], k[None, :]
    xy_weight = weights[:, None]*weights[None, :]
    v1 = current((x, y), pol1, params)
    v2 = current((x, y), pol2, params)
    mixed = np.asarray(pol1) * np.asarray(pol2)
    contact = sum(mixed[i] * curvature((x, y), i, params) for i in range(2))
    total = 0j
    for z, wz in zip(k, weights):
        plus = band((x, y, z+q/2), params)
        minus = band((x, y, z-q/2), params)
        rho1 = first_order(plus, minus, v1, w)
        rho2 = first_order(minus, plus, v2, w)
        # Each block contributes once at each possible final momentum.
        density = (trace_product(readout(plus, 2*w), v1 @ rho2 - rho1 @ v2)
                   + trace_product(readout(minus, 2*w), v2 @ rho1 - rho2 @ v1))
        if mixed.any():
            mid = band((x, y, z), params)
            occ = mid[2]
            density += trace_product(readout(mid, 2*w), contact @ occ - occ @ contact)
        total += wz*np.sum(xy_weight*density)
    assert abs(total.imag) < 2e-11
    return float(total.real)


def gauge_witness(k, q, w, params):
    # Two pure gauge legs. Compare the complete diagonal-in-k density MATRIX
    # with the explicit gauge change of the filled projector at second order.
    x, y, z = k
    center = band((x, y, z), params)
    h, e, p = center
    rhs = np.zeros((4, 4), complex)
    first_err = 0.
    expected = 2*p.copy()
    for step in (-q, q):
        neighbor = band((x, y, z+step), params)
        # The link at its midpoint gets the lattice gradient of the gauge phase.
        mid = z+step/2
        velocity = params[1]*np.cos(mid)*ALPHA[2] + params[2]*np.sin(mid)*BETA
        delta = 2*np.sin(step/2)*velocity
        outgoing, incoming = w*I4-delta, w*I4+delta
        rho_out = first_order(neighbor, center, outgoing, w)
        rho_in = first_order(center, neighbor, incoming, w)
        first_err = max(first_err, np.max(abs(rho_out - (p-neighbor[2]))))
        rhs += incoming @ rho_out - rho_in @ outgoing
        expected -= neighbor[2]
    seagull = -(2*np.sin(q/2))**2 * curvature(k, 2, params)

    def resolve(source):
        return sum(a @ source @ b / (2*w - (sa-sb)*e)
                   for sa, a in ((-1, p), (1, I4-p))
                   for sb, b in ((-1, p), (1, I4-p)))

    error = np.max(abs(resolve(rhs + seagull @ p - p @ seagull) - expected))
    omitted = np.max(abs(resolve(rhs) - expected))
    assert first_err < 1.e-12 and error < 1.e-12 and omitted > 1.e-3
    return {"first_order_below_1e-12": True, "second_order_below_1e-12": True,
            "second_order_max_error_when_contact_omitted": float(omitted)}


def calc():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    load = lambda key: json.loads((HERE/data[key]).read_text(encoding="utf-8"))
    src, old, collective = load("band_inputs"), load("band_results"), load("collective_results")
    params = [src["mass_rest_gap_half"], *old["calibrated_hopping_and_wilson"]]
    c = src["photon_speed"]
    pole = collective["integration_orders"][data["collective_quadrature_order"]]["qz_in_pi"]["0.0"]
    w = pole["omega"]/2
    q = 2*asin(w/(2*c))
    x, y = (1., 0.), (0., 1.)
    orders = data["quadrature_orders_per_half_axis"]
    by_order = {str(n): kernel(n, w, q, x, y, params) for n in orders}
    vertex = by_order[str(orders[-1])]
    assert abs(vertex - by_order[str(orders[-2])]) < 4e-8
    soft_theta = collective["soft_theta_slope_per_flavor_per_mass_unit"]
    scale = 2*w*(2*np.sin(q/2))
    soft = {}
    for f in data["soft_fractions_of_pole_frequency"]:
        wf = w*f
        qf = 2*asin(wf/(2*c))
        val = kernel(orders[-1], wf, qf, x, y, params)
        soft[str(f)] = val/(2*wf*(2*np.sin(qf/2)))
    alpha, beta = np.deg2rad(data["rotated_linear_analyzers_degrees"])
    holdout = kernel(orders[-1], w, q, (np.cos(alpha), np.sin(alpha)),
                     (np.cos(beta), np.sin(beta)), params)
    reverse = kernel(orders[0], w, q, y, x, params)
    parallel = kernel(orders[0], w, q, x, x, params)
    assert abs(reverse + by_order[str(orders[0])]) < 1.e-10 and abs(parallel) < 1.e-10
    assert abs(holdout-vertex*np.sin(beta-alpha)) < 1.e-10
    assert abs(soft[str(min(data["soft_fractions_of_pole_frequency"]))] /
               (soft_theta/(4*pi*pi)) - 1) < .002
    c2 = data["second_photon_speed"]
    q2 = 2*asin(w/(2*c2))
    v2 = kernel(orders[-1], w, q2, x, y, params)
    assert abs(v2-kernel(orders[-2], w, q2, x, y, params)) < 4e-8
    z = pole["aux_one_quantum_weight_times_N"]
    reduced_amplitude = abs(vertex)*sqrt(z)/(2*w)
    return {"photon_frequency": w, "photon_axial_momentum": q,
            "pole_frequency": 2*w, "N_times_y_line_weight": z,
            "K_xy_by_quadrature_order": by_order, "K_xy_reduced_by_2w_qhat": vertex/scale,
            "soft_limit_theta_prime_m5_over_4pi2": soft_theta/(4*pi*pi),
            "soft_reduced_K_xy": soft,
            "amplitude_ratio_to_soft_magnitude_at_same_modes": abs(vertex)/(soft_theta*scale/(4*pi*pi)),
            "squared_amplitude_ratio_to_soft": (vertex/(soft_theta*scale/(4*pi*pi)))**2,
            "second_propagation_medium": {"speed": c2, "q": q2, "K_xy": v2,
                                          "K_xy_reduced_by_2w_qhat": v2/(2*w*(2*np.sin(q2/2)))},
            "K_yx_at_coarsest_order": reverse, "K_xx_below_1e-10": True,
            "K_rotated": holdout, "rotated_probability_over_xy": (holdout/vertex)**2,
            "gauge_matrix_test": gauge_witness(data["gauge_test_k"], q, w, params),
            "abs_M_xy_times_sqrt_V_over_sqrt_N_per_field_charge_stiffness": reduced_amplitude,
            "abs_M_xy_times_sqrt_V_over_sqrt_N_at_3264_field_strength":
                src["field_charge_squared_times_electric_stiffness"] * reduced_amplitude}


def clean(result):
    if isinstance(result, dict):
        return {k: clean(v) for k, v in result.items()}
    return float(f"{result:.10g}") if isinstance(result, (float, np.floating)) else result


def matches(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(matches(a[k], b[k]) for k in a)
    if isinstance(a, bool):
        return a is b
    return np.isclose(a, b, rtol=2.e-9, atol=2.e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = clean(calc())
    saved = HERE/"results.json"
    if args.check:
        assert matches(output, json.loads(saved.read_text(encoding="utf-8")))
        print("3272 causal two-photon vertex, contact and normalization verified")
    else:
        saved.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
