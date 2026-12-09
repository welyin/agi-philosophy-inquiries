"""Affine transport, finite-coil flux work and independently compensated physical bonds."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def spatial(k, theta):
    return 2*(math.cos(theta)*np.sin(k) - math.sin(theta)*np.sin(3*k))


def masses(theta, gain):
    return [gain*(math.cos(theta) + math.sin(theta))*(math.sqrt(5) + s)/2 for s in (1, -1)]


def geometry(cfg, medium, gamma):
    transform = np.eye(3)
    transform[0, 1] = gamma
    metric = transform @ transform.T
    inverse = np.linalg.inv(metric)
    theta = medium["theta"]
    speed = 2*(math.cos(theta) - 3*math.sin(theta))
    target = np.array(cfg["fixed_lab_receiver"], dtype=float)
    lattice_target = np.linalg.solve(transform, target)
    ray_time = np.linalg.norm(lattice_target)/speed
    normal = np.array([0., 1., 0.])
    flow = speed*(metric @ normal)/math.sqrt(normal @ metric @ normal)
    # Matter wavevector, not ray direction, is set by the same external lattice-independent standing wave.
    p = .16*np.array([1., 1., 0.])/math.sqrt(2)
    k = transform.T @ p
    kinetic = float(spatial(k, theta) @ spatial(k, theta))
    m = masses(theta, medium["internal_gain"])
    return {
        "gamma": gamma, "material_squared_speed_tensor": (speed**2*metric).tolist(),
        "electric_per_lab_volume": (medium["electric"]*metric).tolist(),
        "inverse_permeability_per_lab_volume": (medium["magnetic"]*inverse).tolist(),
        "index_of_fixed_target": lattice_target.tolist(), "soft_wave_fixed_target_time": ray_time,
        "soft_wave_comoving_target_time": np.linalg.norm(target)/speed,
        "energy_velocity_for_lab_y_wave_normal": flow.tolist(),
        "fixed_lab_oblique_heavy_light_energy": [float(math.sqrt(mm*mm + kinetic)) for mm in m],
    }


def support_calibration(cfg, medium):
    theta = medium["theta"]
    n = cfg["servo_quadrature_folded"]
    k = (np.arange(n) + .5)*math.pi/n - math.pi/2
    nearest = 2*math.cos(theta)*np.sin(k)
    third = -2*math.sin(theta)*np.sin(3*k)
    f = nearest + third
    x, y, z = np.ix_(f**2, f**2, f**2)
    derivatives = np.zeros(2)
    for m in masses(theta, medium["internal_gain"]):
        energy = np.sqrt(m*m + x + y + z)
        for i, term in enumerate((nearest, third)):
            derivatives[i] -= np.mean((f*term)[None, :, None]/energy)
    gamma = cfg["shear_interval"][1]
    length = math.hypot(1, gamma)
    decay = cfg["example_calibrated_amplitude_decay_per_length"]
    bare_cost = -decay*(length - 1)*(derivatives[0] + 3*derivatives[1])
    bare_load = -decay*gamma/length*(derivatives[0] + 3*derivatives[1])
    return {"actual_y_link_length": length, "required_y_gains_one_three":
            [math.exp(n*decay*(length-1)) for n in (1, 3)],
            "sea_derivatives_vs_y_log_amplitudes": derivatives.tolist(),
            "zero_field_mechanical_work_per_site": bare_cost,
            "zero_field_amplitude_control_work_per_site": -bare_cost,
            "zero_field_mechanical_generalized_load_per_site": bare_load}


def fixed_torus(cfg, medium):
    theta = medium["theta"]
    ms = masses(theta, medium["internal_gain"])
    n, nz = cfg["torus_transverse_size"], cfg["torus_z_size"]
    q = 2*math.pi/nz
    reduced = 2*math.pi*np.arange(n//2)/n
    full = 2*math.pi*np.arange(n)/n
    kz = 2*math.pi*np.arange(nz)/nz
    profile = np.cos(kz)
    sine, cosine = math.sin(theta), math.cos(theta)
    sx, sz = np.array([[0, 1], [1, 0]]), np.diag([1, -1])
    gammas = [np.kron(sz, np.eye(2)), np.kron(sx, sz), np.kron(sx, sx)]
    shift = np.roll(np.eye(nz), 1, axis=1)
    long_shift = np.roll(np.eye(nz), 3, axis=1)
    hz = -1j*(cosine*(shift - shift.T) - sine*(long_shift - long_shift.T))
    longitudinal = np.kron(gammas[2], hz)
    x, y, z = np.ix_(spatial(full, theta)**2, spatial(full, theta)**2, spatial(kz, theta)**2)
    flat = -sum(float(np.mean(np.sqrt(m*m + x + y + z))) for m in ms)

    def cost(gamma, sign, amplitude, fixed_gain_at=None):
        twist = amplitude*profile/math.sqrt(2)
        if fixed_gain_at is None:
            length_factor = 1.
        else:
            difference = math.hypot(1, gamma) - math.hypot(1, fixed_gain_at)
            length_factor = math.exp(-cfg["example_calibrated_amplitude_decay_per_length"]*difference)

        def spatial_y(k):
            return 2*(cosine*length_factor*np.sin(k) - sine*length_factor**3*np.sin(3*k))

        xs = [np.kron(gammas[0], np.diag(spatial(k + twist, theta))) for k in reduced]
        ys = [np.kron(gammas[1], np.diag(spatial_y(k + (gamma + sign)*twist))) for k in reduced]
        baseline_y = spatial_y(full)[None, :, None]**2
        zero_field = -sum(float(np.mean(np.sqrt(m*m + x + baseline_y + z))) for m in ms)
        energy = 0.
        for xx in xs:
            for yy in ys:
                eigen = np.linalg.eigvalsh(longitudinal + xx + yy)
                energy -= sum(np.mean(np.hypot(m, eigen)) for m in ms)
        return float(energy/len(reduced)**2 - zero_field)

    # Independent finite-periodic-box spectral response, with all diamagnetic terms and no zero-mode subtraction.
    fy = spatial(full, theta)[None, :, None]
    fx = spatial(full, theta)[:, None, None]
    fz = spatial(kz, theta)[None, None, :]
    fz_plus = np.roll(fz, -1, axis=2)
    gy = 2*(cosine*np.cos(full) - 3*sine*np.cos(3*full))[None, :, None]
    fyy = -2*(cosine*np.sin(full) - 9*sine*np.sin(3*full))[None, :, None]
    curvature = 0.
    for m in ms:
        base = m*m + fx**2 + fy**2
        energy, shifted = np.sqrt(base + fz**2), np.sqrt(base + fz_plus**2)
        weight = gy**2/4*(1 + (m*m + fx**2 - fy**2 + fz*fz_plus)/(energy*shifted))
        curvature += 2*np.mean(-fy*fyy/(2*energy) - 2*weight/(energy+shifted))
    assert abs(cost(0, 1, 0)) < 2.e-12
    gamma = cfg["shear_interval"][1]
    delta = cfg["shear_derivative_step"]
    rows = []
    for a in cfg["external_phase_amplitudes"]:
        cases = []
        for sign in (-1, 1):
            value = cost(gamma, sign, a)
            mirrored = cost(-gamma, -sign, a)
            load = (cost(gamma + delta, sign, a) - cost(gamma - delta, sign, a))/(2*delta)
            fixed_knob = (cost(gamma + delta, sign, a, gamma) -
                          cost(gamma - delta, sign, a, gamma))/(2*delta)
            assert abs(mirrored-value) < 2.e-12
            cases.append({"sign": sign, "cost": value, "mirror_cost": mirrored,
                          "controlled_path_shear_load_per_site": load,
                          "mechanical_load_per_site_zero_field_subtracted": fixed_knob,
                          "gain_control_load_per_site_zero_field_subtracted": load - fixed_knob,
                          "quadratic_cost": a*a*curvature*(1 + (gamma+sign)**2)/8,
                          "quadratic_shear_load": a*a*curvature*(gamma+sign)/4})
        rows.append({"amplitude": a, "coil_minus_plus": cases,
                     "energy_contrast_per_a_squared": (cases[1]["cost"] - cases[0]["cost"])/a**2})
    target = gamma*curvature/2
    assert abs(rows[0]["energy_contrast_per_a_squared"]/target - 1) < .02
    return {"physical_sites": n*n*nz, "q": q, "flat_sea_energy_per_site": flat,
            "finite_q_zero_field_transverse_kernel": curvature,
            "finite_q_kernel_over_four_sine_squared": curvature/(2*math.sin(q/2))**2,
            "quadratic_contrast_per_a_squared": target, "source_cases": rows}


def run(cfg):
    medium = cfg["parent_bulk"]
    shears = [cfg["shear_interval"][0], 0., cfg["shear_interval"][1]]
    return {"geometry": [geometry(cfg, medium, gamma) for gamma in shears],
            "servo": support_calibration(cfg, medium), "finite_box": fixed_torus(cfg, medium)}


def verify(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            verify(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            verify(x, y)
    else:
        assert math.isclose(a, b, rel_tol=2.e-6, abs_tol=1.e-10), (a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run(json.loads((HERE / "inputs.json").read_text(encoding="utf8")))
    dest = HERE / "results.json"
    if parser.parse_args().check:
        verify(result, json.loads(dest.read_text(encoding="utf8")))
        print("3420 affine common tensors, finite-coil work and support controls verified")
    else:
        dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
