"""Compute relaxed dark dimers, hybrid sound waves and the finite release."""
import argparse
import json
import math
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parent


class Chain:
    def __init__(self, data):
        self.U = data["onsite_repulsion"]
        self.t0 = data["hopping_at_unit_spacing"]
        self.alpha = data["hopping_exponential_slope"]
        self.beta = data["core_repulsion_exponential_slope"]
        self.core = data["core_repulsion_per_copy_at_unit_spacing"]
        self.mass = data["bead_mass_per_copy"]
        self.n = data["dimer_copies_per_bond"]
        self.L = data["periodic_bonds"]

    def orbitals(self, strain):
        t = self.t0 * np.exp(-self.alpha * strain)
        return t, np.hypot(self.U, 4 * t)

    def ground(self, strain):
        _, gap = self.orbitals(strain)
        return (self.U - gap) / 2

    def tension(self, strain, active):
        t, gap = self.orbitals(strain)
        return (-self.beta * self.core * np.exp(-self.beta * strain)
                + active * 8 * self.alpha * t ** 2 / gap)

    def static_release(self):
        lo, hi = 0., .25
        for _ in range(60):
            center = (hi + lo) / 2
            other = -center / (self.L - 1)
            if self.tension(center, 1 - 1 / self.n) > self.tension(other, 1):
                hi = center
            else:
                lo = center
        strain = np.full(self.L, -center / (self.L - 1))
        strain[0] = center
        return strain

    def response(self):
        t, gap = self.orbitals(0)
        force = 8 * self.alpha * t ** 2 / gap
        matrix_element = 2 * self.alpha * t * self.U / gap
        fast = self.beta ** 2 * self.core - self.alpha * force
        static = fast - 2 * matrix_element ** 2 / gap
        return gap, force, matrix_element, fast, static


def spectrum(chain):
    gap, force, matrix_element, fast, static = chain.response()
    q = 2 * np.pi * np.arange(chain.L) / chain.L
    lap = 4 * np.sin(q / 2) ** 2
    target = lap * static / chain.mass
    total = gap ** 2 + lap * fast / chain.mass
    high = (total + np.sqrt(total ** 2 - 4 * gap ** 2 * target)) / 2
    low = target * gap ** 2 / high
    high_weight = (target - low) / (high - low)
    low_weight = 1 - high_weight
    omega = [np.sqrt(low), np.sqrt(high)]
    weights = [low_weight, high_weight]
    quantum_variance = sum(np.dot(w[1:], o[1:]) for w, o in zip(weights, omega))
    quantum_variance /= 2 * chain.n * static * chain.L
    return q, omega, weights, quantum_variance


def linear_read(chain, modes, distance, time, window):
    q, omega, weights, _ = modes
    _, force, _, _, static = chain.response()
    phase = np.cos(q[1:] * distance)
    value = np.zeros_like(phase)
    area = np.zeros_like(phase)
    for full_o, full_w in zip(omega, weights):
        o, w = full_o[1:], full_w[1:]
        value += w * (np.cos(o * time) - 1)
        area += w * ((np.sin(o * (time + window)) - np.sin(o * time)) / o - window)
    factor = force / (chain.n * static * chain.L)
    return factor * (phase @ value), -force * factor * (phase @ area)


def finite_evolution(chain, initial, starts, window, step):
    # A Hamiltonian drift and an exact fixed-distance spin/force substep.
    strain = initial.copy()
    velocity = np.zeros(chain.L)
    t, gap = chain.orbitals(strain)
    sx, sy, sz = 4 * t / gap, np.zeros(chain.L), chain.U / gap
    areas = {j: 0. for j in starts}
    point = {}
    original_gap = (gap - chain.U) / 2
    steps = round((max(starts.values()) + window) / step)

    def energy():
        thop, _ = chain.orbitals(strain)
        elastic = chain.core * np.exp(-chain.beta * strain)
        matter = (chain.U / 2) * (1 - sz) - 2 * thop * sx
        return chain.n * np.sum(chain.mass * velocity ** 2 / 2 + elastic + matter)

    initial_energy = energy()
    windows = {j: (round(a / step), round((a + window) / step)) for j, a in starts.items()}
    for frame in range(steps + 1):
        for j, (begin, end) in windows.items():
            if begin <= frame <= end:
                if frame == begin:
                    point[j] = strain[j] - initial[j]
                local_gap = (chain.orbitals(strain[j])[1] - chain.U) / 2
                areas[j] += (local_gap - original_gap[j]) * step * (
                    .5 if frame in (begin, end) else 1.)
        if frame == steps:
            break
        strain += step / 2 * (np.roll(velocity, -1) - velocity)
        t, gap = chain.orbitals(strain)
        ax, az = -4 * t / gap, -chain.U / gap
        angle = gap * step
        sine, cosine = np.sin(angle), np.cos(angle)
        along = ax * sx + az * sz
        cross_x, cross_y, cross_z = -az * sy, az * sx - ax * sz, ax * sy
        integrated_sx = (ax * along * step + (sx - ax * along) * sine / gap
                         + cross_x * (1 - cosine) / gap)
        impulse = (-step * chain.beta * chain.core * np.exp(-chain.beta * strain)
                   + 2 * chain.alpha * t * integrated_sx)
        sx, sy, sz = (sx * cosine + cross_x * sine + ax * along * (1 - cosine),
                      sy * cosine + cross_y * sine,
                      sz * cosine + cross_z * sine + az * along * (1 - cosine))
        velocity += (impulse - np.roll(impulse, 1)) / chain.mass
        strain += step / 2 * (np.roll(velocity, -1) - velocity)
    assert np.max(np.abs(sx ** 2 + sy ** 2 + sz ** 2 - 1)) < 1e-9
    return point, areas, energy() - initial_energy, chain.n * chain.mass * sum(velocity)


def compute(d):
    chain = Chain(d)
    gap, force, vertex, fast, static = chain.response()
    speed = math.sqrt(static / chain.mass)
    strain = chain.static_release()
    current_ground = chain.ground(strain)
    injected_acoustic_energy = chain.n * np.sum(
        chain.core * np.expm1(-chain.beta * strain) + current_ground - chain.ground(0))
    q, omega, weights, zero_variance = modes = spectrum(chain)
    starts = {j: round(j / speed) for j in d["remote_bonds"]}
    window = d["Ramsey_duration"]
    analytic = {j: linear_read(chain, modes, j, time, window) for j, time in starts.items()}
    solutions = [finite_evolution(chain, strain, starts, window, step)
                 for step in d["integration_steps"]]
    readings = {}
    for j, time in starts.items():
        point, area = analytic[j]
        fine_point, fine_area = solutions[-1][0][j], solutions[-1][1][j]
        readings[str(j)] = {
            "start": time, "linear_strain_increment": point,
            "linear_T_or_odd_clock_phase_increment": area,
            "linear_upper_even_phase_increment": 2 * area,
            "finite_mean_field_strain_increment": fine_point,
            "finite_integral_of_frozen_line_shift": fine_area,
            "step_halving_change_of_phase": fine_area - solutions[0][1][j],
            "independent_on_off_strain_pairs_for_SNR1_at_linear_mean":
                math.ceil(2 * zero_variance / point ** 2),
        }
    assert abs(chain.tension(0., 1.)) < 1e-12
    assert abs(solutions[-1][3]) < 1e-9
    assert 0 < injected_acoustic_energy < -current_ground[0]
    return {
        "baseline": {"T_gap": -chain.ground(0.), "odd_gap": chain.U - chain.ground(0.),
                     "upper_even_gap": gap, "ground_energy_derivative": force,
                     "even_interband_force_matrix_element": vertex, "unrelaxed_modulus": fast,
                     "relaxed_modulus": static, "sound_speed": speed,
                     "linear_quantized_local_strain_sd": math.sqrt(zero_variance)},
        "zone_edge": {"lower_frequency": omega[0][chain.L // 2],
                      "upper_frequency": omega[1][chain.L // 2],
                      "upper_fraction_of_static_strain_response": weights[1][chain.L // 2]},
        "actual_source": {
            "relaxed_source_strain": strain[0], "other_strain": strain[1],
            "frozen_release_T": -current_ground[0], "frozen_release_odd": chain.U - current_ground[0],
            "excess_ground_surface_energy_after_release": injected_acoustic_energy,
            "linear_radiated_energy": force ** 2 * (1 - 1 / chain.L) / (2 * chain.n * static),
            "nonlinear_mean_field_energy_drift_fine": solutions[-1][2],
            "final_total_momentum_fine": solutions[-1][3]},
        "remote": readings,
    }


def tidy(obj):
    if isinstance(obj, dict):
        return {k: tidy(v) for k, v in obj.items()}
    if isinstance(obj, (np.floating, float)):
        return 0.0 if abs(obj) < 1e-10 else float(f"{obj:.8g}")
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = tidy(compute(json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))))
    path = ROOT / "results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise SystemExit("3543 results mismatch")
        print("3543 OK")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
