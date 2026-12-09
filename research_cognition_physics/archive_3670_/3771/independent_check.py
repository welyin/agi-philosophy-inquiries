"""Two extracted odd-charge carriers and their original partner; no main results imported."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def triple(a, b, c):
    return np.kron(np.kron(a, b), c)


def review(inputs):
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    basis = np.eye(8, dtype=complex)
    ket = (basis[0] + basis[-1]) / math.sqrt(2)
    ghz = np.outer(ket, ket.conj())
    pop = np.diag([1, 0, 0, 0, 0, 0, 0, 1])
    coherence = (triple(x, x, x) - triple(x, y, y) -
                 triple(y, x, y) - triple(y, y, x)) / 4
    witness = (pop + coherence) / 2
    assert np.allclose(witness, ghz)

    # The electron path tags and the decoded echo commute with the controlled marker.
    # Order P, A, B, marker. A and B each carry one electron throughout this stage.
    echo_rows = []
    archive = {}
    phases = [u * math.pi for u in inputs["crosscheck_phases_rad_in_units_of_pi"]]
    for store_marker in (False, True):
        pre = np.zeros((8, 2), dtype=complex)
        pre[0, 0] = 1 / math.sqrt(2)
        pre[-1, int(store_marker)] = 1 / math.sqrt(2)
        reduced = pre @ pre.conj().T
        name = "temporary_neutral_tag" if store_marker else "coherent_both_odd_carriers"
        archive[name] = {
            "encoded_population": float(np.trace(pop @ reduced).real),
            "physical_ABC_fidelity_after_extraction": float(np.trace(witness @ reduced).real),
            "single_carrier_eigenvalues": [0.5, 0.5],
        }
        echoes = []
        for theta_a in phases:
            for theta_b in phases:
                after = pre.copy()
                after[-1] *= np.exp(1j * (theta_a + theta_b))
                if store_marker:  # actual inverse controlled write during ordinary return
                    after[-1] = after[-1, ::-1].copy()
                decoded = np.array([after[0, 0], 0j, 0j, after[-1, 0]])
                echoes.append(round(float(np.vdot(decoded, np.kron(x, x) @ decoded).real), 12))
        echo_rows.append(echoes)
    assert echo_rows[0] == echo_rows[1]
    assert np.allclose(echo_rows, [[1, 0, 0, -1]] * 2)

    # Exact single-island four-fermionic-mode, same-spin hopping. Ordering s0,s1,d0,d1.
    annih = []
    for mode in range(4):
        mat = np.zeros((16, 16), dtype=complex)
        for state in range(16):
            if state & (1 << mode):
                parity = (state & ((1 << mode) - 1)).bit_count() % 2
                mat[state ^ (1 << mode), state] = (-1) ** parity
        annih.append(mat)
    number = sum(a.conj().T @ a for a in annih)
    hop = sum(annih[j + 2].conj().T @ annih[j] +
              annih[j].conj().T @ annih[j + 2] for j in range(2))
    eig, vec = np.linalg.eigh(hop)
    op = (vec * np.exp(-1j * math.pi * eig / 2)) @ vec.conj().T
    assert np.allclose(hop @ number, number @ hop)
    assert np.allclose(op[np.ix_([4, 8], [1, 2])], -1j * np.eye(2))

    v = (inputs["original_partner_visibility_lower"] *
         inputs["per_endpoint_accepted_mode_overlap_lower"] ** 2 *
         math.cos(inputs["absolute_total_residual_phase_rad"]))
    bad = inputs["arbitrary_bad_event_fraction"]
    sys = inputs["score_systematic_halfwidth"]
    lo = (1 - bad) * (1 + v) / 2 - bad - sys
    hi = (1 - bad) / 2 + bad + sys
    threshold = (lo + hi) / 2
    gap = (lo - hi) / 2
    alpha = inputs["per_tail_probability"]
    lna = math.log(1 / alpha)
    n = math.ceil(2 * lna / gap ** 2)
    prob = inputs["event_ready_probability_lower_per_initial_trigger"]
    # E[N]=mu. P(N<n) <= exp[-(mu-n)^2/(2mu)].
    shots = math.ceil((n + lna + math.sqrt(lna ** 2 + 2 * lna * n)) / prob)
    mu = shots * prob
    return {
        "predictions_for_runtime_models": archive,
        "unchallenged_echo_both_models": echo_rows,
        "same_site_two_rail_authenticated_swap_time_ns": 1e9 / (4 * inputs["extraction_g_over_2pi_hz"]),
        "trusted_positive_real_conditional_coherence": v,
        "positive_score_lower": lo,
        "biseparable_score_upper": hi,
        "decision_threshold": threshold,
        "event_ready_challenges_required": n,
        "max_total_initial_attempts_per_candidate": shots,
        "shortfall_probability_upper": math.exp(-((mu - n) ** 2) / (2 * mu)),
        "one_sided_score_error_upper": math.exp(-n * gap ** 2 / 2),
        "classification_or_no_sample_union_upper": 2 * alpha
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    result = review(json.loads((ROOT / "independent_inputs.json").read_text(encoding="utf-8")))
    target = ROOT / "independent_results.json"
    if args.check:
        assert result == json.loads(target.read_text(encoding="utf-8"))
        print("3771 two physical carrier challenge, coherent echo spoof, and finite bounds verified")
    else:
        target.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
