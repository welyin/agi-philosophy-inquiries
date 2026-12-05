"""Finite-scale observability of the LO singlet pion-pair GDA in Belle's bins."""

import argparse
from decimal import Decimal as D, localcontext
import hashlib
from itertools import product
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def solve(matrix, rhs):
    """Small linear solve using decimal Gaussian elimination with pivoting."""
    rows = [list(row) + [val] for row, val in zip(matrix, rhs)]
    size = len(rows)
    for j in range(size):
        best = max(range(j, size), key=lambda i: abs(rows[i][j]))
        rows[j], rows[best] = rows[best], rows[j]
        pivot = rows[j][j]
        assert abs(pivot) > D("1e-60")
        rows[j] = [v / pivot for v in rows[j]]
        for i in range(size):
            if i != j:
                factor = rows[i][j]
                rows[i] = [v - factor * w for v, w in zip(rows[i], rows[j])]
    return [row[-1] for row in rows]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def parameters(n, nf):
    cf, ca, tf = D(4)/3, D(3), D(1)/2
    harmonic = sum(D(1)/k for k in range(2, n+2))
    numerator = n*n + 3*n + 4
    qq = cf * (D(1)/2 - D(1)/((n+1)*(n+2)) + 2*harmonic)
    qg = -(D(n)/3)*nf*tf*numerator/(n*(n+1)*(n+2))
    gq = -(D(3)/n)*2*cf*numerator/((n+1)*(n+2)*(n+3))
    gg = ca*(D(1)/6 - D(2)/(n*(n+1)) - D(2)/((n+2)*(n+3)) + 2*harmonic) + D(2)*nf*tf/3
    gap = ((qq - gg)**2 + 4*qg*gq).sqrt()
    low, high = (qq + gg - gap)/2, (qq + gg + gap)/2
    if n == 1:
        assert abs(low) < D("1e-60")
        low = D(0)
    return qq, qg, gq, gg, low, high


def clean(values):
    if isinstance(values, D):
        if abs(values) < D("1e-55"):
            return 0.0
        return float(format(values, ".11g"))
    if isinstance(values, (tuple, list)):
        return [clean(value) for value in values]
    if isinstance(values, dict):
        return {key: clean(value) for key, value in values.items()}
    return values


def process(data):
    config = data["benchmark_only"]
    nf, pi, alpha = config["Nf"], D(config["pi"]), D(config["alpha_s_at_lowest_Q"])
    beta = D(11) - D(2)*nf/3
    scales = list(map(D, data["q2_gev2"]))
    # tau = log(alpha(Q0)/alpha(Q)); kernel rows exp(-tau * exponent).
    tau = [(1 + beta*alpha*(q2/scales[0]).ln()/(4*pi)).ln() for q2 in scales]
    exponents, quark_response, eig = [], {}, {}
    for n in config["harmonic_orders"]:
        qq, qg, gq, gg, low, high = parameters(n, nf)
        powers = [2*low/beta, 2*qq/beta, 2*high/beta]
        exponents.extend(powers)
        eig[str(n)] = {"gamma_QQ_QG_GQ_GG": [qq, qg, gq, gg], "exponents_minus_NS_plus": powers}
        high_weight = (qq-low)/(high-low)
        quark_response[n] = [(1-high_weight)*(-t*powers[0]).exp() + high_weight*(-t*powers[2]).exp() for t in tau]
        assert 0 < high_weight < 1
    matrix = [[(-t*p).exp() for p in exponents] for t in tau]
    # Normalize the one-dimensional null vector by its conserved column.
    z = [D(1)] + solve([row[1:] for row in matrix], [-row[0] for row in matrix])
    maxnorm = max(map(abs, z))
    assert max(abs(dot(row, z)) for row in matrix) < D("1e-55")
    single_order = [row[:3] for row in matrix]
    seed = [single_order[i] for i in (0, 2, 4)]
    inverse = [solve(list(zip(*seed)), [D(i == j) for i in range(3)]) for j in range(3)]
    amp_linf = [sum(map(abs, row)) for row in inverse]
    weights = [solve(list(zip(*seed)), single_order[i]) for i in (1, 3)]
    example_seed = [D(1), D("0.9"), D("0.8")]
    predicted_pairs = []
    for s2, s3 in product((1, -1), repeat=2):
        signed = [example_seed[0], s2*example_seed[1], s3*example_seed[2]]
        predicted_pairs.append([abs(dot(w, signed)) for w in weights])
    # Normalized to the modulus of either initially cancelling contribution.
    leakage = [r3-r1 for r3,r1 in zip(quark_response[3], quark_response[1])]
    assert leakage[0] == 0 and all(v < 0 for v in leakage[1:])
    return clean({
        "mode_parameters": eig,
        "one_loop_scale_coordinate": tau,
        "single_order_n1_weights_bins_2_4_from_1_3_5": weights,
        "n1_absolute_error_amplification_each_mode_for_three_seed_amplitudes": amp_linf,
        "example_amplitude_moduli_unmeasured_seeds_1_09_08_four_allowed_pairs": predicted_pairs,
        "quark_only_original_null_surviving_signed_fraction": leakage,
        "original_null_absolute_hard_without_charge_half_factor": [D(5)/9*D(2)/35*x for x in leakage],
        "five_by_six_null_eigenmode_vector_linf_one": [x/maxnorm for x in z],
        "conserved_amplitude_shift_for_unit_coefficient_linf": 1/maxnorm,
        "absolute_sum_coefficients_to_hide_a_unit_conserved_shift": sum(map(abs, z))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    with localcontext() as ctx:
        ctx.prec = 82
        encoded = (json.dumps(process(data), indent=2, allow_nan=False) + "\n").encode()
    saved = ROOT / "results.json"
    if args.check:
        if saved.read_bytes() != encoded:
            raise SystemExit("results.json differs")
    else:
        with saved.open("xb") as f:
            f.write(encoded)
    print("2406 main", hashlib.sha256(encoded).hexdigest()[:12])


if __name__ == "__main__":
    main()
