"""Infer the registered gaps from signed exchanges and predict an unused transition."""
import argparse
import itertools
import json
from math import pi, sin, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PAIRS = list(itertools.combinations(range(3), 2))
STATES = [(a, b, c, k) for a, b, c in itertools.product((0, 1), repeat=3) for k in range(3)]


def coefficients(state):
    a, b, c, bank = state
    sites = (a, b, c)
    return np.array([a, b, c, int(bank >= 1), int(bank >= 2),
                     *(sites[i] * sites[j] for i, j in PAIRS)], dtype=int)


def transition(site, spectators, bank):
    before = tuple(int(i in spectators) for i in range(3)) + (bank,)
    after = tuple(int(i == site or i in spectators) for i in range(3)) + (bank - 1,)
    return before, after


def line(edge):
    before, after = edge
    return coefficients(after) - coefficients(before)


def hamiltonian(params, site, triple_shift=0):
    energies = [coefficients(state) @ params + triple_shift * np.prod(state[:3]) for state in STATES]
    matrix = np.diag(energies)
    for i, state in enumerate(STATES):
        if not state[site] and state[-1] > 0:
            other = list(state)
            other[site], other[-1] = 1, state[-1] - 1
            j = STATES.index(tuple(other))
            matrix[i, j] = matrix[j, i] = sqrt(state[-1])
    return matrix


def transfer(params, site, edge, time, triple_shift=0):
    energy, basis = np.linalg.eigh(hamiltonian(params, site, triple_shift))
    i, j = (STATES.index(state) for state in edge)
    return float(abs(np.sum(basis[j] * np.exp(-1j * energy * time) * basis[i])) ** 2)


def analytic_transfer(detuning, bank, time):
    frequency = sqrt(4 * bank + detuning**2)
    return 4 * bank / frequency**2 * sin(time * frequency / 2)**2


def run():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    params = np.array(cfg["site_gaps"] + cfg["bank_successive_gaps"] + cfg["pair_shifts_AB_AC_BC"])
    time = pi * cfg["one_quantum_pulse_time_over_pi"]
    t = [transition(i, (), 1) for i in range(3)]
    s = [transition(i, (), 2) for i in range(3)]
    u = {(i, j): transition(j, (i,), 1) for i in range(3) for j in range(3) if i != j}
    rows_one = np.array([line(edge) for edge in t])
    rows_two = np.array([line(edge) for edge in [*s, *u.values()]])
    rows = np.vstack([rows_one, rows_two])
    assert np.linalg.matrix_rank(rows_two) == 6 and np.linalg.matrix_rank(rows) == 7
    assert np.all(rows @ np.array([1, 1, 1, 1, 1, 0, 0, 0]) == 0)
    t_read = rows_one @ params
    s_read = np.array([line(edge) @ params for edge in s])
    u_read = {pair: line(edge) @ params for pair, edge in u.items()}
    assert np.allclose(t_read - s_read, params[4] - params[3])
    for k, (i, j) in enumerate(PAIRS):
        assert np.isclose(u_read[i, j] - t_read[j], params[5+k])
        assert np.isclose(u_read[j, i] - t_read[i], params[5+k])

    # A genuinely unused three-excitation transition with two occupied spectators.
    holdout = transition(2, (0, 1), 1)
    predicted = u_read[0, 2] + u_read[1, 2] - t_read[2]
    assert np.isclose(predicted, line(holdout) @ params)
    width = 3 * cfg["per_line_error"]
    bounds = (predicted - width, predicted + width)
    real_transfer = transfer(params, 2, holdout, time)
    assert np.isclose(real_transfer, analytic_transfer(predicted, 1, time), atol=1e-12)
    triple = 2 * sqrt(3) - predicted
    changed_transfer = transfer(params, 2, holdout, time, triple)
    assert changed_transfer < 1e-22
    sector12 = [i for i, state in enumerate(STATES) if sum(state) in (1, 2)]
    sector2 = [i for i, state in enumerate(STATES) if sum(state) == 2]
    gap = cfg["countermodel_site_and_bank_gap"]
    baseline = np.array([gap] * 5 + [0] * 3, dtype=float)
    difference = np.array([0, 0, 0, 1, 0, 1, 1, 1]) * (2 * sqrt(3))
    for site in range(3):
        change = hamiltonian(baseline + difference, site) - hamiltonian(baseline, site)
        assert np.allclose(change[np.ix_(sector2, sector2)], 2 * sqrt(3) * np.eye(7))
        change3 = hamiltonian(params, site, triple) - hamiltonian(params, site)
        assert np.all(change3[np.ix_(sector12, sector12)] == 0)
    first = [transfer(spec, 0, t[0], time) for spec in (baseline, baseline + difference)]
    assert np.allclose(first, [1, 0], atol=1e-12)
    epsilon = cfg["test_contrast_transfer_error"]
    hot = cfg["preparation_hot_probability"]
    rounded = lambda x: round(float(x), 10) + 0.0
    return {
        "ranks_N2_then_N1_and_N2": [6, 7],
        "signed_lines_N1": list(map(rounded, t_read)),
        "signed_lines_bank2": list(map(rounded, s_read)),
        "lines_one_spectator": {"ABC"[i] + "->" + "ABC"[j]: rounded(x) for (i, j), x in u_read.items()},
        "bank_anharmonicity": rounded(t_read[0] - s_read[0]),
        "held_out_C_with_AB_line": rounded(predicted),
        "held_out_line_interval": list(map(rounded, bounds)),
        "conditional_transfer_range_from_interval": [rounded(analytic_transfer(x, 1, time)) for x in reversed(bounds)],
        "held_out_transfer_conditional_and_per_preparation": list(map(rounded, [real_transfer, hot * real_transfer])),
        "matched_lower_shells_three_body_alternative_transfer": rounded(changed_transfer),
        "matched_N2_two_models_N1_transfer": list(map(rounded, first)),
        "residual_detuning_bound_at_registered_error_for_bank1_bank2":
            [rounded(2 * sqrt(b * epsilon / (1 - epsilon))) for b in (1, 2)]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.check:
        assert result == json.loads((HERE / "results.json").read_bytes())
        print("Two material sectors, signed exchange spectra and independent third-sector prediction verified")
    else:
        print(json.dumps(result, indent=2))
