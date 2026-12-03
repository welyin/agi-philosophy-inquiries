"""Resolve the accepted gate into independently calibrated energy bins."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rounded(value):
    return np.round(value, 10).tolist()


def table(eta, contrast):
    hot = (1 + contrast * np.array([1, 1, -1, -1])) / 2
    return np.vstack((eta * hot, eta * (1 - hot)))


def budgets(b):
    return b.mean(axis=1), np.square(np.sqrt(b).sum(axis=1)) / 16


def vec(matrix):
    return matrix.T.reshape(-1) / 2


def projector(vector):
    return np.outer(vector, vector.conj())


def simulate(ideal, b, target):
    """Exact Choi extension for a selected allocation of the ideal overlap."""
    d = np.diag(np.sqrt(b))
    flip = np.kron([[0, 1], [1, 0]], np.eye(2))
    cap = np.square(np.sqrt(b).sum()) / 16
    t = target / cap
    assert -1e-12 <= t <= 1 + 1e-12
    t = np.clip(t, 0, 1)
    j = t * projector(vec(ideal @ d)) + (1 - t) * projector(vec(flip @ ideal @ d))
    assert np.linalg.eigvalsh(j)[0] >= -1e-12
    effect = 4 * np.trace(j.reshape(4, 4, 4, 4), axis1=1, axis2=3)
    assert np.allclose(effect, np.diag(b))
    assert np.isclose(np.vdot(vec(ideal), j @ vec(ideal)), target)
    return j


def compute():
    cfg = load(HERE / "inputs.json")
    gate = load(HERE / cfg["historic_gate_inputs"])[cfg["historic_gate_key"]]
    eta = np.array(gate["basis_efficiency"])
    ideal = np.diag(gate["ideal_phases"])
    p, fidelity = eta.mean(), gate["success_process_fidelity"]
    assert np.isclose(p, gate["mean_efficiency"])
    total_overlap = p * fidelity
    a, b = np.sqrt(eta).reshape(2, 2).sum(axis=1)
    overlap_needed = (16 * total_overlap - a*a - b*b) / (2*a*b)
    d_limit = np.sqrt(1 - overlap_needed**2)
    design = cfg["binary_receiver_design"]
    d = design["control_contrast_admission_example"]
    observed = table(eta, d)
    rates, caps = budgets(observed)
    floors = np.maximum(0, total_overlap - caps[::-1])
    ceilings = np.minimum(caps, total_overlap)
    for h in range(2):
        for edge in (floors[h], ceilings[h]):
            parts = [None, None]
            parts[h] = simulate(ideal, observed[h], edge)
            parts[1-h] = simulate(ideal, observed[1-h], total_overlap - edge)
            assert np.isclose(np.trace(parts[0] + parts[1]), p)
    rank_one = ideal @ np.diag(np.sqrt(eta) * np.exp(1j*np.array(
        [np.arccos(overlap_needed)] * 2 + [0] * 2)))
    pure = projector(vec(rank_one))
    assert np.linalg.matrix_rank(pure, tol=1e-12) == 1
    assert np.isclose(np.vdot(vec(ideal), pure @ vec(ideal)), total_overlap)
    assert np.allclose(rank_one.conj().T @ rank_one, np.diag(eta))
    F_low = fidelity - gate["fidelity_error"]
    d_high = design["contrast_resolution_example"]
    true = table(eta, d_high)
    f = design["symmetric_classical_readout_flip_example"]
    response = np.array([[1-f, f], [f, 1-f]])
    blurred = response @ true
    assert np.allclose(np.linalg.solve(response, blurred), true)
    assert np.allclose(blurred, table(eta, (1-2*f)*d_high))
    assert budgets(true)[1].sum()/p < fidelity < budgets(blurred)[1].sum()/p
    assert np.isclose(budgets(table(eta, d_limit))[1].sum(), total_overlap)
    e = cfg["side_energy_example"]
    quantum = e["h_J_s"] * e["c_m_s"] / (e["wavelength_nm"] * 1e-9)
    return {
        "published_summary_central": {"p": p, "F": fidelity, "pF": rounded(total_overlap)},
        "contrast_limit_central": {
            "required_histogram_overlap": rounded(overlap_needed),
            "d_max": rounded(d_limit),
            "F_max_no_record": rounded(budgets(table(eta, 0))[1].sum()/p),
            "F_max_perfect_HV_record": rounded(budgets(table(eta, 1))[1].sum()/p)
        },
        "designed_hot_cold": {
            "contrast": d, "b": rounded(observed), "p_bin": rounded(rates),
            "ideal_overlap_caps": rounded(caps), "sharp_F_lo": rounded(floors/rates),
            "sharp_F_hi": rounded(ceilings/rates), "F_max": rounded(caps.sum()/p),
            "each_sign_GHZ_lower": rounded(np.maximum(0, 2*floors/rates-1)),
            "hot_unconditional_witness": rounded(floors[0]-rates[0]/2),
            "hot_lower_with_only_other_bin_probability": rounded((total_overlap-rates[1])/rates[0]),
            "input_F_needed_for_each_sign_hot_witness": rounded((caps[1]+.75*rates[0])/p),
            "hot_F_lower_if_only_input_F_drops_to_0_79": rounded((p*F_low-caps[1])/rates[0]),
            "constructive_endpoints_checked": 4,
            "same_summary_coherent_map_rank": 1,
            "coherent_map_relative_phase_rad": rounded(np.arccos(overlap_needed))
        },
        "design_resolution_stress": {
            "true_contrast": d_high, "raw_contrast": rounded(d_high*(1-2*f)),
            "classical_flip": f, "F_cap_true": rounded(budgets(true)[1].sum()/p),
            "F_cap_raw": rounded(budgets(blurred)[1].sum()/p)
        },
        "separate_receiver_energy_example": {
            "side_quantum_J": float(f"{quantum:.10g}"),
            "mean_accepted_hot_energy_per_prepared_pair_J": float(f"{rates[0]*quantum:.10g}")
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(compute(), indent=2, ensure_ascii=False) + "\n").encode()
    result = HERE / "results.json"
    if args.check:
        if result.read_bytes() != data:
            raise SystemExit("Stored results differ")
    else:
        with result.open("xb") as file:
            file.write(data)
    print(hashlib.sha256(data).hexdigest()[:12])
