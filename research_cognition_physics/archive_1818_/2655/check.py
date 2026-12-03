"""Compare a cavity shear histogram, sudden-switch work spectroscopy and reset heat."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
PARAMS = json.loads((BASE / "inputs.json").read_text(encoding="utf-8"))


def cavity(q, sign):
    return np.sqrt(np.cosh(2 * q) + sign * 0.6 * np.sinh(2 * q))


def cavity_slope(q, sign):
    return (np.sinh(2 * q) + sign * 0.6 * np.cosh(2 * q)) / cavity(q, sign)


def rounded(x):
    return round(float(x), 9)


def grid_run(count):
    wall = PARAMS["q_wall"]
    eta = PARAMS["hbar_over_sqrt_I_Delta"]
    beta = PARAMS["beta_Delta"]
    step = 2 * wall / (count + 1)
    q = -wall + step * np.arange(1, count + 1)
    hop = eta**2 / (2 * step**2)
    shear = np.sinh(2 * q)
    f = cavity(q, -1) - cavity(q, 1)
    slope = cavity_slope(q, -1) - cavity_slope(q, 1)
    potential = 0.5 * PARAMS["K_over_Delta"] * q**2 + cavity(q, 1)
    H = np.diag(2 * hop + potential) - hop * (np.eye(count, k=1) + np.eye(count, k=-1))
    energy, u = np.linalg.eigh(H)
    thermal = np.exp(-beta * (energy - energy[0]))
    thermal /= thermal.sum()
    position = (u**2) @ thermal
    mirror = u[::-1, :]
    overlap = mirror.T @ u
    # Rows are final energies, columns are initial energies.
    joint = overlap**2 * thermal[np.newaxis, :]
    work = energy[:, None] - energy[None, :]
    moments = [np.sum(joint * work**power) for power in (1, 2, 3, 4)]
    chart = -1.2 * shear / (np.sqrt(np.hypot(1, shear) + 0.6 * shear)
                              + np.sqrt(np.hypot(1, shear) - 0.6 * shear))
    geom = [position @ chart**power for power in (1, 2, 3)]
    next_rho = (u[:-1, :] * u[1:, :]) @ thermal
    lattice_correction = hop * (next_rho @ np.diff(f)**2)
    continuum_formula = 0.5 * eta**2 * (position @ slope**2)
    assert np.max(abs(chart - f)) < 2e-13
    assert max(abs(moments[i] - geom[i]) for i in (0, 1)) < 2e-11
    assert abs(moments[2] - geom[2] - lattice_correction) < 2e-10
    assert abs(joint.sum() - 1) < 1e-12
    ratio = joint > 1e-11
    ratio &= joint.T > 1e-11
    log_err = abs(np.log(joint[ratio] / joint.T[ratio]) - beta * work[ratio])
    assert log_err.max() < 1e-8
    # Gibbs endpoint energies agree by reflection; no further work in reset.
    heat_dump = position @ f
    assert heat_dump > 0 and lattice_correction > 0
    u0 = PARAMS["ramsey_time_Delta_over_hbar"]
    fringe = np.sum(joint * np.exp(1j * work * u0))
    naive = position @ np.exp(1j * f * u0)
    window = PARAMS["work_window_Delta"]
    missing = abs(work) > window
    # Strict moment tail bound in continuum uses the separately measured kinetic energy.
    kinetic = thermal @ energy - position @ potential
    bound = np.exp(wall)
    max_f = cavity(wall, 1) - cavity(wall, -1)
    # For each mode |epsilon'|<=epsilon, |epsilon''|=(2-epsilon'^2/epsilon^2)epsilon<=2epsilon.
    fourth_upper = (max_f**2 + 2 * eta**2 * bound
                    + eta * (2 * bound) * np.sqrt(2 * kinetic))**2
    assert fourth_upper > moments[3]
    # Convert a histogram with declared support and total variation error into a heat interval.
    edge = np.linspace(-wall, wall, PARAMS["shape_bins"] + 1)
    hist, _ = np.histogram(q, bins=edge, weights=position)
    values = cavity(edge, -1) - cavity(edge, 1)
    assert np.all(np.diff(values) < 0)
    tv = PARAMS["histogram_tv"]
    bounds = [hist @ values[1:] - tv * np.ptp(values), hist @ values[:-1] + tv * np.ptp(values)]
    assert bounds[0] <= heat_dump <= bounds[1]
    return {
        "n": count,
        "reset_heat_into_bath_over_Delta": rounded(heat_dump),
        "mean_quadrupole_over_4mL2": rounded(position @ shear),
        "TPM_moments": [rounded(x) for x in moments],
        "shape_moments_of_switch_energy": [rounded(x) for x in geom],
        "third_moment_lattice_quantum_term": rounded(lattice_correction),
        "third_term_from_continuum_shape_formula_on_grid": rounded(continuum_formula),
        "complex_fringe_at_holdout": [rounded(fringe.real), rounded(fringe.imag)],
        "naive_shape_only_fringe": [rounded(naive.real), rounded(naive.imag)],
        "nominal_high_work_absolute_third_moment": rounded(np.sum(joint[missing] * abs(work[missing])**3)),
        "kinetic_mean_over_Delta": rounded(kinetic),
        "continuum_fourth_moment_budget_if_this_kinetic_bound_is_certified": rounded(fourth_upper),
        "shape_bin_heat_interval_with_tv": [rounded(x) for x in bounds],
        "negative_work_probability": rounded(joint[work < 0].sum()),
    }


def compute():
    runs = [grid_run(n) for n in PARAMS["mesh_sizes"]]
    best, previous = runs[-1], runs[-2]
    variation = abs(best["reset_heat_into_bath_over_Delta"] - previous["reset_heat_into_bath_over_Delta"])
    assert variation < 0.0002
    assert abs(best["third_moment_lattice_quantum_term"] - best["third_term_from_continuum_shape_formula_on_grid"]) < 0.00001
    return {"round": 2655, "runs": runs, "last_mesh_heat_difference": rounded(variation)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    mode = parser.parse_args()
    result = compute()
    encoded = json.dumps(result, sort_keys=True, indent=2) + "\n"
    target = BASE / "results.json"
    if mode.check:
        if json.loads(target.read_text(encoding="utf-8")) != result:
            raise SystemExit("2655 replay differs")
    else:
        target.write_text(encoded, encoding="utf-8")
    print("2655 main", hashlib.sha256(encoded.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
