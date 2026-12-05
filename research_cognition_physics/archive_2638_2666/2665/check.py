"""Independent finite calculations for pressure-as-charge during a local collision."""

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def rounded(value):
    return round(float(value), 10)


def pressure_pair(p, mass):
    return p * p / math.hypot(p, mass)


def pair_gate(g, duration):
    odd = np.array([[1, -1], [-1, 1]], dtype=float) / 2
    return np.eye(2) + (np.exp(-2j * g * duration) - 1) * odd


def compute(cfg):
    mass = Fraction(cfg["mass"])
    p = Fraction(cfg["momentum"])
    energy = Fraction(math.isqrt((mass * mass + p * p).numerator),
                      math.isqrt((mass * mass + p * p).denominator))
    assert energy ** 2 == mass ** 2 + p ** 2
    loss = p ** 2 / energy
    g = float(Fraction(cfg["pair_gate_rate"]))
    gate_time = math.pi / (2 * g)
    source = np.diag([float(loss), 0])
    history = []
    for fraction in [0, 0.25, 0.5, 0.75, 1]:
        u = pair_gate(g, fraction * gate_time)
        psi = u[:, 0]
        population = abs(psi[0]) ** 2
        q_read = (psi.conj() @ source @ psi).real
        assert np.allclose(u.conj().T @ u, np.eye(2))
        assert abs(population - math.cos(g * fraction * gate_time) ** 2) < 1e-12
        history.append([fraction, rounded(population), rounded(q_read)])
    local_h = np.array([[1., -1.], [-1., 1.]]) * g
    ham = local_h + 2 * float(energy) * np.eye(2)
    assert np.linalg.eigvalsh(ham).min() > 0
    assert np.linalg.norm(ham @ u - u @ ham) < 1e-12

    beta = Fraction(cfg["boost_z"])
    inv_gamma_sq = 1 - beta ** 2
    gamma = Fraction(math.isqrt(inv_gamma_sq.denominator),
                     math.isqrt(inv_gamma_sq.numerator))
    assert gamma * gamma * inv_gamma_sq == 1
    axis_energies = [gamma * (energy + beta * p), gamma * (energy - beta * p)]
    across_energies = [gamma * energy, gamma * energy]
    axis_pz = [gamma * (p + beta * energy), gamma * (-p + beta * energy)]
    across_pz = [gamma * beta * energy] * 2
    assert sum(axis_energies) == sum(across_energies) and sum(axis_pz) == sum(across_pz)
    assert all(e * e - z * z == mass * mass for e, z in zip(axis_energies, axis_pz))
    assert all(e * e - z * z - p * p == mass * mass
               for e, z in zip(across_energies, across_pz))

    def trace_pressure(energies):
        return sum((e - mass * mass / e) / 3 for e in energies)

    scalar_delta = trace_pressure(across_energies) - trace_pressure(axis_energies)
    # Boost in x instead of z, with the centre-of-mass rotation in the x-y plane.
    # Four copies rotated by successive quarter turns keep all longitudinal stresses zero.
    def planar_four_copies(energies, px_values, py_values):
        tensor = [[Fraction(0) for _ in range(4)] for _ in range(4)]
        for e, x, y in zip(energies, px_values, py_values):
            for _ in range(4):
                momentum = [e, x, y, Fraction(0)]
                assert e * e - x * x - y * y == mass * mass
                for i in range(4):
                    for j in range(4):
                        tensor[i][j] += momentum[i] * momentum[j] / e
                x, y = -y, x
        return tensor

    before_tensor = planar_four_copies(axis_energies, axis_pz, [0, 0])
    after_tensor = planar_four_copies(across_energies, across_pz, [p, -p])
    delta_tensor = [[after_tensor[i][j] - before_tensor[i][j] for j in range(4)]
                    for i in range(4)]
    planar_delta = 6 * scalar_delta
    expected_diagonal = [0, planar_delta, planar_delta, 0]
    assert all(delta_tensor[i][j] == (expected_diagonal[i] if i == j else 0)
               for i in range(4) for j in range(4))
    count = cfg["cuts_ring_sites"]
    a, b = cfg["cuts_centres"]
    rho_start = np.zeros(count)
    rho_end = np.zeros(count)
    rho_start[a] = float(loss)
    rho_end[b] = float(loss)
    reference = np.zeros(count)
    reference[b] = -float(loss)
    field = np.cumsum(rho_start + reference)
    divergence = field - np.roll(field, 1)
    assert np.allclose(divergence, rho_start + reference)
    defect = divergence - (rho_end + reference)
    cut_sums = []
    for site in (a, b):
        indices = [(site + offset) % count for offset in range(-cfg["cut_radius"],
                                                                cfg["cut_radius"] + 1)]
        cut_sums.append(rounded(defect[indices].sum()))
    cos_mode = np.cos(2 * np.pi * np.arange(count) / count)
    mode_difference = cos_mode @ (rho_end - rho_start)
    assert abs(defect.sum()) < 1e-12 and all(abs(v) > 1 for v in cut_sums)
    cone = math.radians(cfg["angular_half_width_degrees"])
    dp = float(Fraction(cfg["momentum_half_width"]))
    lower_bound = (pressure_pair(float(p) - dp, float(mass)) * math.cos(cone) ** 2
                   - pressure_pair(float(p) + dp, float(mass)) * math.sin(cone) ** 2)
    remaining = (lower_bound - 2 * cfg["readout_error_per_pressure"]
                 - cfg["readout_error_net_boundary_flux_change"])
    assert remaining > 0

    # |X,j> and |Z,j+1> have identical total charge. Unpaired edge states pass unchanged.
    slots = cfg["charge_register_initial_level_count"]
    size = slots + 1
    comp_u = np.eye(2 * size)
    for j in range(slots):
        lo, hi = j, size + j + 1
        comp_u[[lo, hi], :] = comp_u[[hi, lo], :]
    total_charge = np.concatenate([1 + np.arange(size), np.arange(size)])
    assert np.array_equal(comp_u.T @ comp_u, np.eye(2 * size))
    assert np.array_equal(comp_u.T @ np.diag(total_charge) @ comp_u, np.diag(total_charge))
    return {
        "mass_shell_energy": str(energy), "one_pair_charge_drop": str(loss),
        "pair_four_momentum_both": [str(2 * energy), 0, 0, 0],
        "pair_gate_half_period": rounded(gate_time),
        "local_hamiltonian_extrema_with_rest_energy": [rounded(v) for v in np.linalg.eigvalsh(ham)],
        "gate_elapsed_fraction_x_probability_pressure": history,
        "closed_ring": {"zero_mode_change": rounded(defect.sum()), "signed_cut_defects": cut_sums,
                        "first_cosine_source_change_unnormalized": rounded(mode_difference)},
        "boosted_collision": {"axial_energies": [str(v) for v in axis_energies],
                              "across_energies": [str(v) for v in across_energies],
                              "common_total_energy_pz": [str(sum(axis_energies)), str(sum(axis_pz))],
                              "isotropic_pressure_change": str(scalar_delta)},
        "four_tangent_pairs": {"initial_stress_diagonal": [str(before_tensor[i][i]) for i in range(4)],
                               "final_stress_diagonal": [str(after_tensor[i][i]) for i in range(4)],
                               "diagonal_change": [str(v) for v in expected_diagonal],
                               "off_diagonal_changes": 0},
        "finite_ports": {"lower_pair_drop": rounded(lower_bound),
                         "guaranteed_difference_after_errors": rounded(remaining)},
        "compensation": {"physical_charge_unit": str(loss), "register_levels": size,
                         "paired_subspaces": slots, "max_fresh_forward_collisions_from_empty": slots}
    }


def main():
    parser = argparse.ArgumentParser()
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--write", action="store_true", help="create the initial result")
    opts.add_argument("--check", action="store_true")
    args = parser.parse_args()
    expected = compute(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    target = HERE / "results.json"
    if args.write:
        with target.open("x", encoding="utf-8", newline="\n") as output:
            output.write(json.dumps(expected, ensure_ascii=False, indent=2) + "\n")
    if json.loads(target.read_text(encoding="utf-8")) != expected:
        raise SystemExit("saved results differ")
    print("2665 main", hashlib.sha256(target.read_bytes()).hexdigest()[:12])


if __name__ == "__main__":
    main()
