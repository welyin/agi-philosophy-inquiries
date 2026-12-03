"""Independent P5ab force-feedback and hidden dissipation checks, with no digitization."""

import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
# Printed Table 1, Elms et al., Biophys J 103, 1490 (2012).
# Distance sum and its published CI are used directly, not independent slope errors.
TABLE = {
    "direct_extension_nm": (19.2, 0.4),
    "active_100Hz_nm": (26.0, 3.2),
    "passive_100Hz_nm": (22.1, 6.6),
    "passive_1000Hz_nm": (19.5, 3.1),
}


def close(left, right):
    assert math.isclose(left, right, rel_tol=2e-12, abs_tol=2e-12), (left, right)


def hidden_ring(unfold, fold, forward):
    """Four physical states alternating F, U. Rows of generator sum to zero."""
    escape = [unfold, fold, unfold, fold]
    generator = [[0.0] * 4 for _ in range(4)]
    for i, rate in enumerate(escape):
        generator[i][i] = -rate
        generator[i][(i + 1) % 4] = rate * forward
        generator[i][(i - 1) % 4] = rate * (1 - forward)
    pi = [0.5 * (fold if i % 2 == 0 else unfold) / (unfold + fold) for i in range(4)]
    for j in range(4):
        close(sum(pi[i] * generator[i][j] for i in range(4)), 0.0)
    entropy = 0.0
    for i in range(4):
        j = (i + 1) % 4
        cw, ccw = pi[i] * generator[i][j], pi[j] * generator[j][i]
        entropy += (cw - ccw) * math.log(cw / ccw)
        close(sum(generator[i][j] for j in range(4) if j % 2 != i % 2), escape[i])
    formula = 2 * unfold * fold / (unfold + fold) * (2 * forward - 1) * math.log(forward / (1 - forward))
    close(entropy, formula)
    return entropy


def results():
    scale = 0.05  # beta times the difference between two physical forces, 1/nm.
    extension, extension_ci = TABLE["direct_extension_nm"]
    rows = {}
    for name, (distance, ci) in TABLE.items():
        rows[name] = {
            "distance_nm_and_marginal_95CI_halfwidth": [distance, ci],
            "two_force_odds_ratio_central_and_rectangle": [
                math.exp(scale * x) for x in (distance, distance - ci, distance + ci)
            ],
        }
    active, active_ci = TABLE["active_100Hz_nm"]
    min_gap = active - active_ci - (extension + extension_ci)
    assert min_gap > 0
    for a, b in [(2.1, 7.9), (10.0, 4.0), (0.01, 10.0)]:
        for lag in (0.001, 0.01, 0.25, 1.0):
            factor = -math.expm1(-(a + b) * lag) / ((a + b) * lag)
            close((a * factor) / (b * factor), a / b)
        for direction_bias in (0.5, 0.8, 0.96):
            hidden_ring(a, b, direction_bias)
    # Geometric central rate scale from the printed passive 1 kHz log-rate; model only.
    k = math.exp(1.5)
    return {
        "DOI": "10.1016/j.bpj.2012.06.051",
        "beta_force_separation_per_nm_design": scale,
        "table_1_RNA_only": rows,
        "active_minus_direct_min_gap_nm_on_reported_rectangle": min_gap,
        "active_over_direct_min_odds_multiplier_on_rectangle": math.exp(scale * min_gap),
        "model_rate_per_s_not_an_individual_molecule": k,
        "model_hidden_cycle": {
            "macro_unfolded_fraction": 0.5,
            "endpoint_flip_after_10ms_both_models": -math.expm1(-2 * k * 0.01) / 2,
            "mean_entropy_production_kB_per_s_by_forward_probability": {
                str(bias): hidden_ring(k, k, bias) for bias in (0.5, 0.8)
            },
        },
    }


def rounded(obj):
    if isinstance(obj, float):
        return round(obj, 10)
    if isinstance(obj, dict):
        return {key: rounded(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [rounded(value) for value in obj]
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = rounded(results())
    encoded = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path = HERE / "independent_results.json"
    if args.check:
        assert path.read_bytes() == encoded
    else:
        path.write_bytes(encoded)
    print(hashlib.sha256(encoded).hexdigest()[:12])
