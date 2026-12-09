"""Directional cones and static reactions of affinely displaced resonant dimer ports."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
ALPHA = INPUT["alpha_at_rest"]
BETA = INPUT["beta_at_rest"]
DELTA = INPUT["symmetric_dimer_energy_at_rest"]
CELL = INPUT["reference_cell_length"]
DIST = INPUT["reference_member_separation"]
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Z = np.diag([1, -1])
GATES = (1j * X, 1j * Z, X @ Z)


def geometry(stretch, offset=1, equal_spacers=False):
    neighbor = (np.arange(3) + offset) % 3
    transverse = stretch[neighbor]
    if equal_spacers:
        transverse = np.full(3, np.prod(stretch) ** (1 / 3))
    radius = np.hypot(CELL * stretch, DIST * transverse) / 2
    scale = (math.hypot(CELL, DIST) / (2 * radius)) ** 3
    return ALPHA * scale, BETA * scale, DELTA / transverse**3


def full_hamiltonian(stretch, lab_momentum):
    # Each high port is explicitly two members with off-diagonal exchange.
    alpha, beta, delta = geometry(stretch)
    h = np.zeros((14, 14), complex)
    for j, phase in enumerate(CELL * stretch * lab_momentum):
        first = slice(2 + 4*j, 4 + 4*j)
        second = slice(4 + 4*j, 6 + 4*j)
        arm = (alpha[j] * I2 + beta[j] * np.exp(-1j*phase) * GATES[j]) / np.sqrt(2)
        h[first, :2] = arm
        h[second, :2] = arm
        h[second, first] = delta[j] * I2
    return h + h.conj().T


def outer_roots(alpha, beta, delta):
    weights = alpha**2 + beta**2
    bound = 1 + np.max(np.abs(delta)) + np.sqrt(weights.sum())
    # The scalar inverse resolvent is strictly increasing between adjacent poles.
    out = []
    for lo, hi in [(-bound, 0.), (delta.max(), bound)]:
        for _ in range(70):
            mid = (lo + hi) / 2
            f = mid - np.sum(weights / (mid - delta))
            if f > 0:
                hi = mid
            else:
                lo = mid
        out.append((lo + hi) / 2)
    return np.array(out)


def observables(stretch, offset=1, equal_spacers=False):
    alpha, beta, delta = geometry(stretch, offset, equal_spacers)
    roots = outer_roots(alpha, beta, delta)
    gaps = roots[:, None] - delta
    weights = alpha**2 + beta**2
    park = 1 / (1 + (weights / gaps**2).sum(axis=1))
    speed = 2 * park[:, None] * alpha * beta * CELL * stretch / np.abs(gaps)
    ratios = speed[1] / speed[0]
    double = ratios[:, None] / ratios
    gap_ratios = np.abs(gaps[0] / gaps[1])
    assert np.allclose(double, gap_ratios[:, None] / gap_ratios, rtol=2e-14)
    return dict(arms_alpha=alpha.tolist(), arms_beta=beta.tolist(),
                gaps_dimer=delta.tolist(), nodes=roots.tolist(), park_weight=park.tolist(),
                speeds_lab=speed.tolist(), pairwise_double_ratios=double.tolist())


def selected_energies(h):
    # Discard only parity-odd member states by a physical, fixed isometry.
    iso = np.zeros((14, 8))
    iso[:2, :2] = np.eye(2)
    for j in range(3):
        s = slice(2 + 2*j, 4 + 2*j)
        for m in range(2):
            row = 2 + 4*j + 2*m
            iso[row:row+2, s] = np.eye(2) / np.sqrt(2)
    even = iso.T @ h @ iso
    assert np.linalg.norm(h @ iso - iso @ even) < 2e-14
    en = np.linalg.eigvalsh(even)
    return en[[0, 1, 6, 7]]


def finite_line_tests(stretch, data):
    speeds = np.array(data["speeds_lab"])
    direction = np.array(INPUT["oblique_lab_wavevector_direction"], float)
    direction /= np.linalg.norm(direction)
    tests = []
    for normal in [*np.eye(3), direction]:
        expected = np.linalg.norm(speeds * normal, axis=1)
        ray = speeds**2 * normal / expected[:, None]
        samples = []
        for step in INPUT["momentum_steps_lab"]:
            levels = selected_energies(full_hamiltonian(stretch, step * normal))
            half_split = (levels[1::2] - levels[::2]) / (2 * step)
            samples.append(dict(lab_wave_number=step, half_split_per_wave_number=half_split.tolist()))
        assert np.max(abs(half_split - expected)) < 7e-7
        samples.append(dict(linear_half_split_per_wave_number=expected.tolist(),
                            linear_group_velocity_lab=ray.tolist()))
        tests.append(dict(normal=normal.tolist(), samples=samples))
    return tests


def forces(stretch, data):
    alpha, beta, delta = geometry(stretch)
    weights = alpha**2 + beta**2
    roots = np.array(data["nodes"])
    gaps = roots[:, None] - delta
    park = np.array(data["park_weight"])
    arm_parts, spacer_parts = [], []
    dist2 = (CELL * stretch)**2 + (DIST * np.roll(stretch, -1))**2
    step = INPUT["length_step_for_virtual_work"]
    derivative_checks = []
    for i in range(3):
        weight_slope = np.zeros(3)
        beside = (i - 1) % 3
        weight_slope[i] = -6 * weights[i] * CELL**2 * stretch[i] / dist2[i]
        weight_slope[beside] = -6 * weights[beside] * DIST**2 * stretch[i] / dist2[beside]
        arms = park * (weight_slope / gaps).sum(axis=1)
        spacer = park * weights[beside] / gaps[:, beside]**2 * (-3 * delta[beside] / stretch[i])
        arm_parts.append(arms)
        spacer_parts.append(spacer)
        direction = np.eye(3)[i]
        def energies(epsilon):
            e = selected_energies(full_hamiltonian(stretch + epsilon * direction, np.zeros(3)))
            return e[[0, 3]]
        difference = (energies(step) - energies(-step)) / (2 * step)
        assert np.max(abs(difference-arms-spacer)) < 8e-8
        derivative_checks.append(difference)
    arm_parts = np.array(arm_parts).T
    spacer_parts = np.array(spacer_parts).T
    total = arm_parts + spacer_parts
    assert np.allclose(total @ stretch, -3 * roots, rtol=2e-12)
    return dict(holder_work_per_df_arms=arm_parts.tolist(),
                holder_work_per_df_internal=spacer_parts.tolist(),
                holder_work_per_df_total=total.tolist(),
                finite_difference=np.array(derivative_checks).T.tolist())


def compute():
    base = np.ones(3)
    f = np.array(INPUT["principal_stretches"])
    ref = observables(base)
    run = observables(f)
    roots = np.array(run["nodes"])
    ene0 = selected_energies(full_hamiltonian(f, np.zeros(3)))
    assert np.allclose(ene0, np.repeat(roots, 2), atol=1e-13)
    volume = float(np.prod(f))
    unit_volume = f / np.cbrt(volume)
    pure = observables(unit_volume)
    assert np.allclose(pure["pairwise_double_ratios"], run["pairwise_double_ratios"])
    assert np.allclose(pure["speeds_lab"], np.array(run["speeds_lab"]) * volume**(2/3))
    reverse = observables(f, offset=-1)
    leveled = observables(f, equal_spacers=True)
    assert np.allclose(leveled["pairwise_double_ratios"], 1)
    for scale in [0.95, 1.04]:
        g = base*scale
        for ctrl in [observables(g, -1), observables(g, equal_spacers=True)]:
            assert np.allclose(ctrl["speeds_lab"], observables(g)["speeds_lab"])
    step = INPUT["length_step_for_virtual_work"]
    y = np.array([0., 1., 0.])
    def ln_double(s):
        return math.log(observables(base + s*y)["pairwise_double_ratios"][0][1])
    analytic = -3 * DELTA * (1/(DELTA-ref["nodes"][0]) + 1/(ref["nodes"][1]-DELTA))
    fd = (ln_double(step) - ln_double(-step)) / (2*step)
    assert math.isclose(fd, analytic, rel_tol=1e-7)
    q = INPUT["momentum_steps_lab"][0]
    splits = []
    for axis in np.eye(3):
        e = selected_energies(full_hamiltonian(f, q * axis))
        splits.append((e[1::2] - e[::2]).tolist())
    xy_ratio = (splits[0][1] / splits[1][1]) / (splits[0][0] / splits[1][0])
    err = INPUT["example_fractional_readout_bound"]
    resolution = dict(lab_wave_number=q, axis_doublet_splittings=splits,
                      xy_ratio=xy_ratio, multiplicative_error_bound=err,
                      xy_interval=[xy_ratio*((1-err)/(1+err))**2,
                                   xy_ratio*((1+err)/(1-err))**2],
                      inverse_min_split_times_2pi=2*math.pi/np.min(splits))
    return dict(undeformed=ref, affine=run, det_affine=volume, unit_volume_stretches=unit_volume.tolist(),
                unit_volume=pure, reversed_member_cycle=reverse, common_spacer_control=leveled,
                finite_spectroscopy=finite_line_tests(f, run), resolution=resolution,
                static_load=forces(f, run),
                work_from_rest_per_prepared_excitation=(roots-np.array(ref["nodes"])).tolist(),
                infinitesimal_dlog_Rxy_per_y_strain=analytic, finite_difference_dlog_Rxy=fd)


def compare(saved, fresh):
    if isinstance(fresh, dict):
        assert saved.keys() == fresh.keys()
        for k in fresh:
            compare(saved[k], fresh[k])
    elif isinstance(fresh, list):
        assert len(saved) == len(fresh)
        for u, v in zip(saved, fresh):
            compare(u, v)
    else:
        assert math.isclose(saved, fresh, abs_tol=8e-9, rel_tol=3e-8), (saved, fresh)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = compute()
    dest = HERE / "results.json"
    if check:
        compare(json.loads(dest.read_text(encoding="utf8")), result)
        print("3376 OK")
    else:
        dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
