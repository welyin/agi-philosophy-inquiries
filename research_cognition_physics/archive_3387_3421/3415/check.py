"""The same stationary band populations load a rotor and drive two current probes."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def folded_grid(size):
    return (np.arange(size) + 0.5) * (math.pi / size) - math.pi / 2


def model(k, theta, j):
    c, s = math.cos(theta), math.sin(theta)
    f = 2 * j * (c * np.sin(k) - s * np.sin(3*k))
    angular = -2 * j * (s * np.sin(k) + c * np.sin(3*k))
    velocity = 2 * j * (c * np.cos(k) - 3*s * np.cos(3*k))
    return f, angular, velocity


def cartesian_sum(vector):
    x, y, z = np.ix_(vector, vector, vector)
    return x + y + z


def channels(theta, k, j, masses):
    f, angular, velocity = model(k, theta, j)
    x, y, z = np.ix_(f**2, f**2, f**2)
    gx, gy, _ = np.ix_(velocity**2, velocity**2, velocity**2)
    numerator = cartesian_sum(f * angular)
    norm_angular = cartesian_sum(angular**2)
    second = norm_angular - (x + y + z)
    v2 = (2*j * (math.cos(theta) - 3*math.sin(theta)))**2
    out = []
    for mass in masses:
        w = mass**2 + x + y + z
        energy = np.sqrt(w)
        angular_slope = -np.mean(numerator / energy) / 2
        stiffness = -np.mean(second / energy - numerator**2 / energy**3) / 2
        induced_inertia = np.mean((norm_angular - numerator**2/w)/(8 * energy**3))
        electric = np.mean(gy * (1 - y/w) / (8 * energy**3))
        magnetic = np.mean(gx * gy * (1 - 5*x*y/w**2) / (8 * energy**3))
        out.append({
            "mean_energy": float(energy.mean()), "negative_band_angle_slope": float(angular_slope),
            "rotor_curvature": float(stiffness), "rotor_induced_inertia": float(induced_inertia),
            "electric": float(electric),
            "magnetic": float(magnetic), "matching_residual": float(magnetic - v2*electric),
        })
    return out, v2


def weighted(rows, weights, key):
    return sum(w * row[key] for row, w in zip(rows, weights))


def equilibrium(s, k, cfg, masses):
    theta = math.atan(s)
    rows, matter = channels(theta, k, cfg["J"], masses)
    heavy, light = rows
    h = cfg["heavy_weight_sum"]
    weights = [h, -h*heavy["negative_band_angle_slope"]/light["negative_band_angle_slope"]]
    return rows, matter, weights


def root_case(cfg, size, masses):
    k = folded_grid(size)

    def residual(s):
        rows, _, weights = equilibrium(s, k, cfg, masses)
        return weighted(rows, weights, "matching_residual")

    lo, hi = cfg["search_bracket_tan_theta"]
    ends = [residual(lo), residual(hi)]
    assert ends[0] > 0 > ends[1]
    for _ in range(37):
        mid = (lo + hi) / 2
        if residual(mid) > 0:
            lo = mid
        else:
            hi = mid
    s = (lo + hi) / 2
    theta = math.atan(s)
    rows, matter, weights = equilibrium(s, k, cfg, masses)
    electric = weighted(rows, weights, "electric")
    magnetic = weighted(rows, weights, "magnetic")
    stiffness = weighted(rows, weights, "rotor_curvature")
    inertia = weighted(rows, weights, "rotor_induced_inertia")
    # An independent angular change keeps the probabilities fixed on the new adiabatic bands.
    offset = 1.e-4
    torques = []
    for angle in (theta - offset, theta, theta + offset):
        displaced, _ = channels(angle, k, cfg["J"], masses)
        torques.append(-weighted(displaced, weights, "negative_band_angle_slope"))
    assert abs(stiffness + (torques[2] - torques[0])/(2*offset)) < 2.e-7
    assert electric > 0 and magnetic > 0 and stiffness > 0 and abs(torques[1]) < 1.e-12
    maximum = 2*cfg["J"] * (math.cos(theta) + math.sin(theta))
    supports = [[2*m, 2*math.sqrt(m*m + 3*maximum**2)] for m in masses]
    excess = sum((2 - w)*row["mean_energy"]/2 for w, row in zip(weights, rows))
    scale = cfg["alternative_occupation_scale"]
    return {
        "mesh": size, "bracket_residuals_for_fixed_heavy_weight": ends,
        "s": s, "theta": theta, "heavy_light_weights": weights,
        "lower_band_probabilities": [(1 + w/2)/2 for w in weights],
        "channels_per_signed_heavy_light": rows, "electric": electric, "magnetic": magnetic,
        "field_speed_squared": magnetic/electric, "matter_speed_squared": matter,
        "fixed_occupancy_angular_stiffness": stiffness, "angle_step": offset,
        "induced_rotor_inertia": inertia,
        "soft_rotor_frequency_two_derivatives": math.sqrt(stiffness/(cfg["free_rotor_inertia_per_site"] + inertia)),
        "alternative": {
            "lower_band_probabilities_heavy_light": [(1 + scale*w/2)/2 for w in weights],
            "electric": scale*electric, "magnetic": scale*magnetic, "angular_stiffness": scale*stiffness,
        },
        "fixed_occupancy_torque_minus_center_plus": torques,
        "preparation_energy_above_full_negative_sea": excess,
        "heavy_light_uniform_pair_frequency_ranges": supports,
    }


def pulse_transform(energy, drive, duration):
    """Exact Fourier transform of a unit-amplitude finite Hann pulse at positive energy."""
    def rectangle(omega):
        phase = omega * duration / 2
        return duration * np.exp(1j*phase) * np.sinc(phase/math.pi)

    def hann(omega):
        side = 2*math.pi / duration
        return rectangle(omega)/2 - (rectangle(omega + side) + rectangle(omega - side))/4

    return (hann(energy - drive) + hann(energy + drive)) / 2


def pulse_work(cfg, state, masses, size, steps):
    pulse = cfg["pulse"]
    theta = state["theta"]
    full = folded_grid(size)
    # Signs of k_x and k_z are degenerate under uniform A_y for the entire drive.
    transverse = model(full[size//2:], theta, cfg["J"])[0]**2
    baseline_y, _, v_y = model(full, theta, cfg["J"])
    y = baseline_y[None, :, None]
    time_step = pulse["duration"] / steps
    outputs = []
    for frequency in pulse["frequencies"]:
        base_work, finite_work = [], []
        for mass in masses:
            transverse_squared = mass**2 + transverse[:, None, None] + transverse[None, None, :]
            energy = np.sqrt(transverse_squared + y*y)
            sin_axis = np.sqrt(transverse_squared) / energy
            cos_axis = y / energy
            current_squared = (v_y[None, :, None] * sin_axis)**2
            transform = pulse_transform(2*energy, frequency, pulse["duration"])
            base_work.append(float(np.mean(energy*current_squared*abs(transform)**2)))
            upper = np.zeros_like(energy, dtype=complex)
            lower = np.ones_like(upper)
            for index in range(steps):
                t = (index + 0.5) * time_step
                phase = pulse["amplitude"] * math.sin(math.pi*t/pulse["duration"])**2 * math.cos(frequency*t)
                fy = model(full + phase, theta, cfg["J"])[0][None, :, None]
                change = fy - y
                longitudinal = energy + change*cos_axis
                off_diagonal = change*sin_axis
                instantaneous = np.sqrt(transverse_squared + fy*fy)
                cosine = np.cos(instantaneous*time_step)
                scale = -1j * np.sin(instantaneous*time_step) / instantaneous
                upper, lower = (
                    cosine*upper + scale*(longitudinal*upper + off_diagonal*lower),
                    cosine*lower + scale*(off_diagonal*upper - longitudinal*lower),
                )
            assert np.max(abs(abs(upper)**2 + abs(lower)**2 - 1)) < 5.e-11
            finite_work.append(float(np.mean(energy * abs(upper)**2)))
        weights = state["heavy_light_weights"]
        linear = sum(a*b for a, b in zip(weights, base_work))
        finite = sum(a*b for a, b in zip(weights, finite_work))
        outputs.append({
            "frequency": frequency, "work_per_amplitude_squared_linear": linear,
            "linear_parts_heavy_light": [a*b for a, b in zip(weights, base_work)],
            "work_per_site_finite": finite,
            "work_per_amplitude_squared_finite": finite/pulse["amplitude"]**2,
        })
    assert outputs[0]["work_per_site_finite"] > 0 > outputs[1]["work_per_site_finite"]
    return {"folded_bins": size, "time_steps": steps, "pulses": outputs}


def compute(cfg):
    masses = [(math.sqrt(5) + sign)*cfg["internal_hopping"]/2 for sign in (1, -1)]
    states = [root_case(cfg, n, masses) for n in cfg["thermodynamic_mesh_per_axis"]]
    pulse = cfg["pulse"]
    # Vary the k grid once, and repeat the larger grid with a smaller evolution step.
    meshes = pulse["quadrature_folded_bins"]
    steps = pulse["midpoint_steps"]
    protocols = [(meshes[0], steps[0]), (meshes[1], steps[0]), (meshes[1], steps[1])]
    return {"masses_heavy_light": masses, "root_cases": states,
            "work_tests": [pulse_work(cfg, states[-1], masses, n, m) for n, m in protocols]}


def verify(actual, expected):
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key, value in actual.items():
            verify(value, expected[key])
    elif isinstance(actual, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            verify(a, b)
    else:
        assert math.isclose(actual, expected, rel_tol=3.e-8, abs_tol=2.e-12), (actual, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    data = compute(cfg)
    target = HERE / "results.json"
    if args.check:
        verify(data, json.loads(target.read_text(encoding="utf8")))
        print("3415 stationary occupations, rotor curvature, and finite pulse work verified")
    else:
        target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
