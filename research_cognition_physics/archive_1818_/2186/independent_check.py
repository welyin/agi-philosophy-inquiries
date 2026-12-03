"""Check two genuine sibling joins and a single physical archive visited twice."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[2] / "猜想" / "知行闭环的分化与物质生成猜想" / "闭环分化验证"))
from quantum_recursive_ports import ENCODE, V
from quantum_loop_inheritance import controlled_flip
from seed_orientation_join import J, OPPOSITE, scatter_write_unscatter

I = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])
H = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
W = -np.kron(J, J)
TOL = 3e-13
Q = Fraction


def same(a, b):
    np.testing.assert_allclose(a, b, atol=TOL, rtol=0)


def original_join():
    seed = np.zeros((2, 4, 4, 2, 4))
    seed[0, :, 0, 0] = np.eye(4)
    out = scatter_write_unscatter(seed)
    same(scatter_write_unscatter(out, inverse=True), seed)
    flags = out[0, :, 0]
    same(flags.reshape(8, 4).T @ flags.reshape(8, 4), np.eye(4))
    return flags.reshape(2, 2, 2, 2, 2)


def material_channels():
    f = original_join()
    # A and B first, then the same A and C. p,q are actual coherent F memories.
    joined = np.einsum("uvpab,xwquc->xvwpqabc", f, f).reshape(8, 2, 2, 8)
    isometry = joined.reshape(32, 8)
    same(isometry.T @ isometry, np.eye(8))
    same(OPPOSITE @ ENCODE, ENCODE)
    same(controlled_flip("S") @ V @ controlled_flip("R") @ np.kron(Z, I), np.kron(H, I))
    archive_rotation = H @ Z
    same(archive_rotation.T @ archive_rotation, I)
    same(W.T @ W, np.eye(4))
    same(np.trace(W), 0.)
    branch_ranks = []
    instruments = {}
    for r in (0, 1):
        t = 1 ^ r
        encoded = np.kron(I, np.kron(I, Z if r else I) @ ENCODE)
        signed_ab = np.kron(W, I)
        same(encoded.T @ signed_ab @ encoded, W)
        branch_ranks.append([[int(np.linalg.matrix_rank(joined[:, p, q] @ encoded, tol=TOL))
                              for q in (0, 1)] for p in (0, 1)])
        for p in (0, 1):
            same(joined[:, p, p ^ t ^ 1] @ encoded, np.zeros((8, 4)))
        for outcome in (0, 1):
            branches = np.zeros((8, 2, 2, 4))
            for p in (0, 1):
                for q in (0, 1):
                    before = X if p else I
                    after = X if q else I
                    amplitude = (after @ archive_rotation @ before)[outcome, 0]
                    branches[:, p, q] = amplitude * joined[:, p, q] @ encoded
            decoded = isometry.T @ branches.reshape(32, 4)
            same(isometry @ decoded, branches.reshape(32, 4))
            d = outcome ^ t
            k = (W if d else np.eye(4)) / np.sqrt(2)
            same(decoded, encoded @ k)
            instruments[t, outcome] = encoded.T @ decoded
    # Full Choi blocks, normalized for two independently supplied Bell pairs.
    good = np.eye(4).ravel() / 2
    bad = W.ravel() / 2
    same(good @ bad, 0.)
    choi = {}
    for label, k in instruments.items():
        v = k.ravel() / 2
        choi[label] = np.outer(v, v)
        same(np.trace(choi[label]), 0.5)
    return branch_ranks, choi


def public_tables(authentic, arrival, flip):
    """Each row is a probability for (public parity, returned report, W phase)."""
    table = {}
    for t in (0, 1):
        for d in (0, 1):
            true_b = t ^ d
            table[t, "late", d] = (1 - arrival) / 4
            for report in (0, 1):
                likelihood = ((1 - flip if report == true_b else flip)
                              if authentic else Q(1, 2))
                table[t, report, d] = arrival * likelihood / 4
    assert sum(table.values()) == 1
    return table


def summarize(table):
    optimum = sum(max(table[t, b, d] for d in (0, 1))
                  for t in (0, 1) for b in (0, 1, "late"))
    blind = sum(table[t, b, 1] for t in (0, 1) for b in (0, 1) if t != b)
    return {"best_return_Bell_fidelity_all_ready": str(optimum),
            "timely_report_disagrees_t_and_two_local_Z_parities_odd": str(blind)}


def verify():
    ranks, choi = material_channels()
    arrival, flip = Q(2, 3), Q(1, 10)
    real = public_tables(True, arrival, flip)
    fake = public_tables(False, arrival, flip)
    for table in (real, fake):
        for t in (0, 1):
            for d in (0, 1):
                assert sum(table[t, b, d] for b in (0, 1, "late")) == Q(1, 4)
    # Same full Choi marginal with either single record and same pair of pages.
    ident, error = 2 * choi[0, 0], 2 * choi[0, 1]
    quantum = (ident, error)
    for t in (0, 1):
        for report in (0, 1, "late"):
            assert sum(real[t, report, d] - fake[t, report, d] for d in (0, 1)) == 0
        same(sum(float(real[t, b, d]-fake[t, b, d])*quantum[d]
                 for b in (0, 1, "late") for d in (0, 1)), np.zeros((16, 16)))
    for b in (0, 1, "late"):
        same(sum(float(real[t, b, d]-fake[t, b, d])*quantum[d]
                 for t in (0, 1) for d in (0, 1)), np.zeros((16, 16)))
    # Locally compare each business with its held partner in Z on a test ensemble.
    for d, matrix in enumerate((np.eye(4), W)):
        amplitude = matrix.reshape(2, 2, 2, 2)/2
        probability = sum(abs(amplitude[a, x, i, j])**2
                          for a in (0, 1) for x in (0, 1)
                          for i in (0, 1) for j in (0, 1)
                          if (a ^ i) == d and (x ^ j) == d)
        same(probability, 1.)
    original, substitute = summarize(real), summarize(fake)
    assert original["best_return_Bell_fidelity_all_ready"] == "23/30"
    assert substitute["best_return_Bell_fidelity_all_ready"] == "1/2"
    assert original["timely_report_disagrees_t_and_two_local_Z_parities_odd"] == "3/10"
    assert substitute["timely_report_disagrees_t_and_two_local_Z_parities_odd"] == "1/6"
    return {"round": 2186, "source": "E on D; F_AB and F_AC on true siblings",
            "order_r_p_q_branch_ranks_on_four_input_dimensions": ranks,
            "archive_rotation": "HZ", "true_public_parity": "1 xor r",
            "error_when_b_differs_from_true_public_parity": "-J_A tensor J_D",
            "all_three_pairwise_marginals_match_including_quantum_business": True,
            "timely_probability": str(arrival), "report_bit_flip_given_timely": str(flip),
            "same_physical_archive": original, "fresh_matched_report": substitute,
            "known_two_page_clean_roundtrip_Bell_fidelity": 1}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(verify(), ensure_ascii=False, indent=2) + "\n").encode("utf8")
    destination = HERE / "independent_results.json"
    if args.check:
        if destination.read_bytes() != data:
            raise SystemExit("Computed results differ from saved results")
    else:
        destination.write_bytes(data)
    print("2186 independent", hashlib.sha256(data).hexdigest()[:12])

