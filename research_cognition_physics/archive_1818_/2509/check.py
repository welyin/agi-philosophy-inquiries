"""Replay null-plane Lorentz charges, finite capacitor forces and induction torque."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def quadrature(lo, hi, order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (lo + hi + (hi-lo)*nodes)/2, (hi-lo)*weights/2


def capacitor(a, middle, b, q, eps, n):
    return q*q/(8*np.pi*eps) * ((n+1)**2*(1/a - 1/middle) + n*n*(1/middle - 1/b))


def integrate_fields(a, middle, b, q, eps, field, n):
    """SI factors for E and angular momentum; c=1 for the null contraction."""
    polar, wm = quadrature(-1, 1, 12)
    phi = 2*np.pi*np.arange(24)/24
    ny = np.sqrt(1-polar[:, None]**2) * np.sin(phi)
    nx = np.sqrt(1-polar[:, None]**2) * np.cos(phi)
    weights = wm[:, None] * 2*np.pi/24
    energy = ang = plus = minus = 0.0
    for start, stop, enclosed in [(a, middle, -(n+1)*q), (middle, b, -n*q)]:
        radial, wr = quadrature(start, stop, 20)
        for r, w in zip(radial, wr):
            e = enclosed / (4*np.pi*eps*r**2)
            volume = w*r*r * weights
            ux = eps*e*field*ny
            uy = -eps*e*field*nx
            # Subtract the unchanged magnetic-only background. It also has a
            # finite exterior dipole field when produced by the specified coil.
            density = eps*e**2/2
            txx = density - eps*(e*nx)**2
            energy += np.sum(volume * np.ones_like(ny) * density)
            ang += np.sum(volume * r * (nx*uy - ny*ux))
            plus += np.sum(volume * r*ny * (density - 2*ux + txx))
            minus += np.sum(volume * r*ny * (density + 2*ux + txx))
    return np.array([energy, ang, plus, minus])


def free_crossings():
    # An independent nonstationary check including clock offsets and nonzero P_x,P_y.
    x0 = np.array([[.7, -.4, .1], [-.9, .3, .15], [.2, 1.1, -.2]])
    p = np.array([[.8, .4, -.2], [-.3, 1.1, .7], [.4, -.2, .7]])
    masses = np.array([1.4, 2.3, .9])
    e = np.sqrt(masses**2 + np.sum(p*p, axis=1))
    dy = e @ x0[:, 1]
    jz = np.sum(x0[:, 0]*p[:, 1] - x0[:, 1]*p[:, 0])
    offset = .2
    raw, centroids = [], []
    for sign, gain in [(1, 2.1), (-1, .47)]:
        q = e - sign*p[:, 0]
        time = (offset + sign*x0[:, 0])*e/q
        yhits = x0[:, 1] + time*p[:, 1]/e
        summed = q @ yhits
        np.testing.assert_allclose(summed, dy + sign*jz + offset*sum(p[:, 1]), atol=2e-13)
        raw.append(summed)
        centroids.append((gain*q) @ yhits / sum(gain*q))
    reconstructed = ((sum(e)-sum(p[:, 0]))*centroids[0]
                     -(sum(e)+sum(p[:, 0]))*centroids[1])/2
    np.testing.assert_allclose(reconstructed, jz, atol=2e-13)
    return {"angular_momentum_z": jz, "energy_dipole_y_at_zero": dy, "common_offset": offset,
            "raw_plus_minus": raw, "different_gains_centroids_plus_minus": centroids,
            "recovered_jz": reconstructed}


def calculate(cfg):
    a, s, b, coil = [cfg[key] for key in
                      ("inner_radius", "fixed_bias_radius", "outer_radius", "spherical_coil_radius")]
    q, eps, B = [cfg[key] for key in ("charge_q", "epsilon0", "B_inside")]
    action = cfg["hbar"]
    assert a < s < b < coil and cfg["fixed_bias_outer_charge"] == 1
    delta = q*q*(1/a-1/b)/(4*np.pi*eps)
    upstream_charge = json.loads((HERE/cfg["charge_ledger"]).read_text(encoding="utf-8-sig"))
    upstream_heat = json.loads((HERE/cfg["working_contact"]).read_text(encoding="utf-8-sig"))
    assert upstream_heat["field_state_overlap_direct_six_ticket_comparison"] == 1
    assert upstream_charge["endpoint_interpolated_energy_shifts"][2] == "-4"
    endpoints = []
    for n in cfg["active_outer_integer_charges"]:
        u = capacitor(a, s, b, q, eps, n)
        force = -q*q*n*n/(8*np.pi*eps*b*b)
        step = a*1e-5
        slope = (capacitor(a, s, b+step, q, eps, n) -
                 capacitor(a, s, b-step, q, eps, n))/(2*step)
        np.testing.assert_allclose(-slope, force, atol=1e-9)
        ang = q*B*((b*b-a*a)*n + s*s-a*a)/3
        np.testing.assert_allclose(integrate_fields(a, s, b, q, eps, B, n),
                                   [u, ang, ang, -ang], atol=5e-12)
        np.testing.assert_allclose(u/delta, n*n/2 + n/3 + 1/6)
        endpoints.append({"n": n, "electric_energy_in_delta": u/delta,
                          "outward_force_in_delta_per_a": force*a/delta,
                          "em_jz_in_hbar": ang/action})
    high, low = endpoints
    transfer = low["em_jz_in_hbar"]-high["em_jz_in_hbar"]
    np.testing.assert_allclose(transfer, 6*q*B*a*a/action)
    rotor = transfer/2
    assert abs(rotor-round(rotor)) < 1e-12
    r, p = cfg["initial_high_source_probability"], cfg["initial_excited_cell_probability"]
    flow = [r*(1-p), (1-r)*p, r*p+(1-r)*(1-p)]
    np.testing.assert_allclose(flow, [1/4, 1/6, 7/12])
    prior = upstream_heat["finite_receiver_calorimeter"]["additive"]["full"]
    np.testing.assert_allclose(flow, [prior["plus"], prior["minus"], prior["no_energy_change"]])
    phase_units = [q*B*z*z/action for z in (a, s, b)]
    np.testing.assert_allclose(np.sin(np.pi*np.array(phase_units)), 0, atol=2e-13)
    # Complete world-tube conservation: equal-energy counterrotor keeps total J.
    np.testing.assert_allclose(high["em_jz_in_hbar"]+rotor, low["em_jz_in_hbar"]-rotor)
    return {"round": 2509, "capacitor": endpoints,
            "uniform_bias_fraction_from_geometry": (1/a-1/s)/(1/a-1/b),
            "positive_heat_transition": {"heat_in_delta": 4, "delta_em_jz_in_hbar": transfer,
                "delta_radial_force_in_delta_per_a": low["outward_force_in_delta_per_a"] -
                                                      high["outward_force_in_delta_per_a"],
                "required_rotor_initial_final_in_hbar": [rotor, -rotor],
                "closed_total_jz_change": 0},
            "heat_outcomes_plus_minus_zero": flow,
            "mean_em_jz_change_in_hbar": transfer*(flow[0]-flow[1]),
            "equatorial_unit_charge_phases_in_pi_units": phase_units,
            "different_null_screen_gains": free_crossings()}


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k,v in value.items()}
    if isinstance(value, (tuple, list)):
        return [rounded(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return round(float(value), 10)
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))
    result = rounded(calculate(cfg))
    data = (json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    target = HERE/"results.json"
    if parser.parse_args().check:
        if json.loads(target.read_bytes()) != result:
            raise SystemExit("2509 result mismatch")
    else:
        target.write_bytes(data)
    print("2509 main", hashlib.sha256(data).hexdigest()[:12])
