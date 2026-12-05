"""Check finite two-end calorimetry, forces and a position-moment witness."""
import argparse
import hashlib
import importlib.util
import json
from math import cos, pi, sin, sqrt
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 11) or 0.0
    return x


def load_material(path):
    config = json.loads(path.read_bytes())
    spec = importlib.util.spec_from_file_location("inherited_exchange", path.with_name("check.py"))
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    basis, z, x = previous.exchange_device(config["four_spin_material"])
    return config, basis.T @ z @ basis, basis.T @ x @ basis


def evolution(matrix, duration, hbar):
    vals, vecs = np.linalg.eigh(matrix)
    return (vecs * np.exp(-1j * duration * vals / hbar)) @ vecs.conj().T


def trace(matrix):
    return float(np.trace(matrix).real)


def reconstruct_three(diagonal):
    c = np.diag(diagonal).copy()
    for i, j, other in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        c[i, j] = c[j, i] = (diagonal[other]-diagonal[i]-diagonal[j])/2
    return c


def run():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    source, z, x = load_material((HERE / cfg["material"]).resolve())
    a, b = source["actual_clamp_step"], source["angle_per_displacement"]
    gap, hbar = source["gap"], source["hbar"]
    omega = gap / hbar
    s = np.tanh(source["beta_gap"] / 2)
    pg, pe = (1 + s) / 2, (1 - s) / 2
    ident = np.eye(2)
    energy_projectors = [(ident-z)/2, (ident+z)/2]
    fmax = gap*b/2
    time = pi*cfg["phase_window_omega_T_over_pi"]/omega
    read_angle = pi*cfg["right_force_read_angle_over_pi"]
    nu, eta = sin(read_angle), cos(read_angle)
    coeffs = {"gap_length": np.array([-1, 0, 1]),
              "arm_imbalance": np.array([1, -2, 1])}
    settings = {"left_only": [a, 0, 0], "right_only": [0, 0, a],
                "common_ends": [a, 0, a], "opposed_ends": [-a, 0, a],
                "rigid_all_three": [a, a, a]}

    def spin_h(q):
        return gap*(cos(b*q)*z + sin(b*q)*x)/2

    def heat(q):
        return gap*s*sin(b*q/2)**2

    def thermal(q):
        return (ident - 2*s*spin_h(q)/gap)/2

    def pulse_receipts(q):
        excited = trace(thermal(0) @ (ident + 2*spin_h(q)/gap)/2)
        return [pe*(1-excited), pg*(1-excited)+pe*excited, pg*excited]

    # Actual conditional excursions of the right-end probe, followed by a path-Y read.
    h = pi/(2*b)
    right = evolution(spin_h(h), read_angle/omega, hbar)
    left = evolution(spin_h(-h), read_angle/omega, hbar)
    instruments = {v: (right+1j*v*left)/2 for v in (-1, 1)}
    out = {}
    curvature = gap*s*b*b/2
    noncollinear = np.array([[2., -1., -1.], [0., 2., -2.]])
    rank_two = noncollinear.T @ noncollinear
    np.testing.assert_allclose(reconstruct_three(rank_two.diagonal()), rank_two)
    assert np.linalg.matrix_rank(rank_two) == 2
    positions = np.array(cfg["baseline_positions"], dtype=float)
    masses = np.array(cfg["masses"], dtype=float)
    width = cfg["initial_position_standard_deviation"]
    for name, g in coeffs.items():
        assert sum(g) == 0
        receipts = {}
        for setting, displacements in settings.items():
            q = float(g @ displacements)
            probs = pulse_receipts(q)
            np.testing.assert_allclose(gap*(probs[2]-probs[0]), heat(q), atol=2e-13)
            receipts[setting] = {"heat": heat(q), "down_zero_up": probs}

        # Start with the left clamp at -a and return all three centers to baseline.
        q_before = -g[0]*a
        initial = thermal(q_before)
        scalar_initial = -fmax*trace(initial @ x)
        ideal_impulse = scalar_initial*sin(omega*time)/omega
        actual = evolution(spin_h(0), time, hbar)
        before_read = actual @ initial @ actual.conj().T
        np.testing.assert_allclose(-fmax*trace(x @ before_read),
                                   scalar_initial*cos(omega*time), atol=2e-13)
        joint = []
        for v, k in instruments.items():
            np.testing.assert_allclose(k.conj().T @ k, (ident-v*nu*x)/2, atol=2e-13)
            post = k @ before_read @ k.conj().T
            final = [trace(post @ pr) for pr in energy_projectors]
            row = [pe*final[0], pg*final[0]+pe*final[1], pg*final[1]]
            joint.append(row)
        joint = np.array(joint)
        assert joint.min() >= 0 and abs(joint.sum()-1)<1e-12
        dq = np.array([-gap, 0, gap])
        expected_v = nu*scalar_initial*cos(omega*time)/fmax
        np.testing.assert_allclose(joint[1].sum()-joint[0].sum(), expected_v, atol=2e-13)
        joint_heat = joint.sum(axis=0) @ dq
        joint_product = float((joint[1]-joint[0]) @ dq)
        np.testing.assert_allclose((joint[1]-joint[0]) @ dq,
                                   gap*s*expected_v/2, atol=2e-13)
        np.testing.assert_allclose(joint_heat, gap*s*(1-eta*cos(b*a))/2, atol=2e-13)

        # Independent finite release bound for minimum-uncertainty incoming packets.
        sigma_q = sqrt(sum(g*g*(width**2+(hbar*time/(2*masses*width))**2)))
        z_fixed = scalar_initial*(1-cos(omega*time))/omega**2
        z_error = fmax*b*sigma_q*(time**2/2+omega*time**3/6)
        mult = 2*float(positions @ g)
        # Rotate with exp(-i b q Y/2). The remaining two-level frequency depends
        # only on the relative momentum. Equal masses and widths factor the Gaussians.
        assert np.all(masses == masses[0])
        inv_relative_mass = sum(g*g/masses)
        sigma_coord = width*np.linalg.norm(g)
        sigma_momentum = hbar/(2*sigma_coord)
        points, weights = np.polynomial.hermite.hermgauss(48)
        momentum = sqrt(2)*sigma_momentum*points
        rates = np.sqrt(omega**2 + (b*inv_relative_mass*momentum)**2)
        kernel = (1-np.cos(rates*time))/rates**2
        z_free = scalar_initial*np.exp(-(b*sigma_coord)**2/2)*(weights @ kernel)/sqrt(pi)
        assert abs(z_free-z_fixed) < z_error
        measured_curve = np.array([(heat(v*1e-4)+heat(-v*1e-4))/1e-8 for v in g])
        np.testing.assert_allclose(reconstruct_three(measured_curve),
                                   curvature*np.outer(g, g), atol=1e-8)
        out[name] = {"finite_heat": receipts,
                     "single_site_heat_curvatures": curvature*g*g,
                     "cross_LR_from_three_diagonals": reconstruct_three(curvature*g*g)[0, 2],
                     "first_held_force": scalar_initial*g,
                     "held_impulse": ideal_impulse*g,
                     "force_meter_and_heat_minus_zero_plus": joint,
                     "mean_meter_times_heat": gap*s*expected_v/2,
                     "same_shot_connected_covariance": joint_product-expected_v*joint_heat,
                     "meter_added_mean_work": joint_heat-heat(a),
                     "release": {"free_packet_q_rms_max": sigma_q, "z_clamped": z_fixed,
                                 "z_error_bound": z_error, "odd_second_moment_nominal": mult*z_fixed,
                                 "odd_second_moment_free_gaussian_quadrature": mult*z_free,
                                 "odd_second_moment_rigorous_interval":
                                     sorted([mult*(z_fixed-z_error),mult*(z_fixed+z_error)])}}
    error = cfg["common_motion_coordinate_error_max"] * max(sum(abs(g)) for g in coeffs.values())
    meter_error = cfg["mean_heat_absolute_read_error"]
    four_end = []
    for route in (np.array([1, -1, 1, -1]), np.array([1, -1, -1, 1])):
        assert sum(route) == 0
        for port in route:
            np.testing.assert_allclose(pulse_receipts(port*a), pulse_receipts(a))
        four_end.append(heat((route[0]+route[2])*a))
    assert 0 < 2*a-error < 2*a+error < pi/b
    return {"round": 2279, "units": cfg["geometry_unit"], "window": time,
            "one_four_spin_four_supports_joint_1_and_3": four_end,
            "right_force_meter_half_displacement": h,
            "finite_heat_comparison": {"q_error": error, "dark_upper": heat(error)+meter_error,
                                       "bright_lower": heat(2*a-error)-meter_error},
            "models": out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    payload = (json.dumps(clean(run()), indent=2, ensure_ascii=False)+"\n").encode()
    target = HERE / "results.json"
    if parser.parse_args().check:
        if payload != target.read_bytes():
            raise SystemExit("2279 output mismatch")
    else:
        target.write_bytes(payload)
    print("2279", hashlib.sha256(payload).hexdigest()[:12])

