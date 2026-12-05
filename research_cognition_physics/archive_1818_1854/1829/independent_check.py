"""Visibility of the original four-leg code through one fixed pair after birth."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import math
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "archive_1234_1280" / "1237" / "check.py"
PAIRS = HERE.parent / "1823" / "check.py"
OUT = HERE / "independent_results.json"
I2, I5 = np.eye(2), np.eye(5)


def check_close(a, b):
    np.testing.assert_allclose(a, b, atol=3e-11, rtol=0)


def run():
    old = runpy.run_path(str(OLD))
    pairs = runpy.run_path(str(PAIRS))
    four = old["singlet_basis"](4)
    sites = old["local_spins"]([2]*4)
    axes = []
    for j in (1, 2, 3):
        dot = sum(sites[0][i] @ sites[j][i] for i in range(3))
        axes.append(2*(I2/4 - four.conj().T @ dot @ four)-I2)
    gram = np.array([[(a@b).trace().real/2 for a in axes] for b in axes])
    check_close(gram, 1.5*np.eye(3)-.5)
    _, birth, rotations, _ = old["carrier"]()
    encoders = np.asarray(rotations) @ birth
    w = pairs["embed_pairs"](old)[(0, 1)]
    measured = w @ w.conj().T
    projectors = [(I2+a)/2 for a in axes]
    categories = [*projectors, I2, I2/4]
    kinds = []
    for encoder in encoders:
        compressed = encoder.conj().T @ measured @ encoder
        hits = [i for i, e in enumerate(categories) if np.linalg.norm(compressed-e)<1e-11]
        assert len(hits) == 1
        kinds.append(hits[0])
    counts = np.bincount(kinds)
    check_close(counts, [96,96,96,48,384])
    # Five orthogonal copies of the old logical qubit in the pure flag.
    flag_recovery_columns = encoders.reshape(720,10) * math.sqrt(5/720)
    check_close(flag_recovery_columns.conj().T @ flag_recovery_columns, np.eye(10))
    check_close(sum(e.conj().T@measured@e for e in encoders)/720, 2*I2/5)

    curve = {}
    for eta in (0., .25, .5, .8, 1.):
        fits = [np.zeros((2,2), complex) for _ in range(3)]
        fidelity_terms = []
        uninformative_index = [0,0]
        for kind, encoder in zip(kinds, encoders):
            # Balance replies inside each uninformative class using the actual
            # permutation flag (no random source is consumed after the read).
            if kind >= 3:
                default_yes = not (uninformative_index[kind-3] % 2)
                uninformative_index[kind-3] += 1
            branch_sum = 0.
            for sign in (1, -1):
                meter = (math.sqrt((1+sign*eta)/2)*measured
                         + math.sqrt((1-sign*eta)/2)*(I5-measured))
                branch = meter @ encoder
                left, singular, right_h = np.linalg.svd(branch, full_matrices=False)
                # On this branch's image the polar recovery acts from dimension
                # five to the original qubit; complete arbitrarily off the image.
                undo = right_h.conj().T @ left.conj().T
                bell_overlap = abs(np.trace(undo @ branch))**2/4
                check_close(bell_overlap, np.sum(singular)**2/4)
                branch_sum += bell_overlap
                effect = branch.conj().T @ branch
                for i in range(3):
                    yes = (sign * gram[i,kind] > 0) if kind < 3 else default_yes
                    if yes:
                        fits[i] += effect/720
            fidelity_terms.append(branch_sum)
        best_e = (1-4*eta/15)/2
        for i, fitted in enumerate(fits):
            check_close(fitted, (I2+4*eta*axes[i]/15)/2)
            check_close(np.linalg.norm(fitted-projectors[i], 2), best_e)
        best_f = (4+math.sqrt(1-eta*eta))/5
        check_close(np.mean(fidelity_terms), best_f)
        curve[str(eta)] = {"old_three_query_worst_probability_error": round(best_e, 10),
                           "restored_Bell_fidelity": round(best_f, 10)}
    return {"schema": 1, "original_permutations": len(encoders),
            "counts_by_old_axis_then_new_new_old_new": [int(x) for x in counts],
            "late_classical_permutation": curve,
            "sharp_end_error": "11/30", "sharp_end_Bell_fidelity": "4/5",
            "no_flag_Bell_fidelity": "1/4", "no_flag_best_old_query_error": "1/2",
            "only_pure_flag_access_recovery_code_dimension": 10}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.check:
        if result != json.loads(OUT.read_bytes()):
            raise SystemExit("Stored independent results differ.")
    else:
        OUT.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("1829 independent PASS", sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
