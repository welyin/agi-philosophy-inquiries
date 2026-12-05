"""Test positive reciprocal completions of the measured, rectangular material table."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def calculate():
    # Published central ratios. Keep a copper column and an aluminium column.
    rows = np.array([[1.002, 1.002*1.009], [1.04, 1.04*1.03]])
    difference = np.array([-1., 1.])
    contrast = float(difference @ rows @ difference)
    cases = []
    for spread in (0.02, 0.2):
        source = np.array([[1, 0], [1, spread]])
        probe = np.array([[cu, (al-cu)/spread] for cu, al in rows])
        vectors = np.vstack([source, probe])
        gram = vectors @ vectors.T
        assert np.allclose(gram[2:, :2], rows) and min(np.linalg.eigvalsh(gram)) > -1e-12
        ss, tt = gram[:2, :2], gram[2:, 2:]
        prediction = rows @ np.linalg.solve(ss, rows.T)
        assert np.allclose(prediction, tt)
        source_norm = float(difference @ ss @ difference)
        probe_norm = float(difference @ tt @ difference)
        assert source_norm*probe_norm >= contrast**2 - 1e-14
        # Additional orthogonal charge, zero on both source compositions.
        extra = np.array([0, 0, 0.1, -0.1])
        changed = gram + np.outer(extra, extra)
        assert np.allclose(changed[:, :2], gram[:, :2])
        witness = float(difference @ (changed[2:, 2:]-prediction) @ difference)
        assert np.isclose(witness, 0.04)
        cases.append({"spread": spread, "source_self_contrast": source_norm,
                      "probe_self_contrast": probe_norm, "cross_readouts": (probe@source.T).tolist(),
                      "extra_probe_contrast_at_fixed_source_table": witness})
    # Source and probe contrasts can be nonzero and mutually perpendicular.
    perpendicular = np.array([[1, 0, 0], [1, .2, 0], [1, 0, 0], [1, 0, .2]])
    g = perpendicular @ perpendicular.T
    assert np.linalg.matrix_rank(g) == 3 and np.allclose(g[2:,:2], np.ones((2, 2)))
    return {"cross_matrix_W_brass_by_Cu_Al": rows.tolist(),
            "central_determinant_if_transferred": float(np.linalg.det(rows)),
            "central_signed_double_difference": contrast, "positive_models": cases,
            "unit_cross_table_rank_three_full_response": g.tolist()}


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, float):
        return float(f"{value:.10g}")
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = clean(calculate())
    output = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.check:
        assert result == json.loads(Path(__file__).with_name("independent_results.json").read_bytes())
        print("1944 rectangular material comparisons", hashlib.sha256(output.encode()).hexdigest()[:12])
    else:
        print(output, end="")
