"""Old reference, independently prepared target, and released Rydberg control."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def signs_test(kraus, ideal):
    """Test the Choi-conditioned bound without assuming equal return probabilities."""
    bell = np.array([1., 0., 0., 1.])/math.sqrt(2)
    states = [np.kron(bell, np.array([1., s])/math.sqrt(2)) for s in (1., -1.)]
    prob, overlaps = [], []
    for state in states:
        correct = np.kron(np.eye(2), ideal) @ state
        vectors = [np.kron(np.eye(2), k) @ state for k in kraus]
        prob.append(sum(np.vdot(x, x).real for x in vectors))
        overlaps.append(sum(abs(np.vdot(correct, x))**2 for x in vectors))
    mean = sum(np.trace(k.conj().T @ k).real for k in kraus)/4
    fidelity = sum(abs(np.trace(ideal.T @ k))**2 for k in kraus)/(16*mean)
    assert np.isclose(np.mean(prob), mean)
    assert np.mean(overlaps) >= mean*fidelity - 1e-12
    conditional = np.array(overlaps)/prob
    assert min(conditional) >= 2*fidelity - 1 - 1e-12
    return fidelity, conditional


def calculate():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    cfg = data["cavity_2022"]
    efficiency = np.array(cfg["basis_efficiency"])
    p, fidelity = cfg["mean_efficiency"], cfg["success_process_fidelity"]
    assert np.isclose(efficiency.mean(), p)
    ideal = np.diag(cfg["ideal_phases"])
    rounded = lambda x: round(float(x), 10)
    rows = []
    for i,j in itertools.combinations(range(4), 2):
        other = [k for k in range(4) if k not in (i, j)]
        length = max(0., 4*math.sqrt(p*fidelity) - np.sqrt(efficiency[other]).sum())
        hit = length**2/4
        eta = (efficiency[i]+efficiency[j])/2
        rows.append({"paths": [cfg["basis"][i], cfg["basis"][j]],
                     "success": rounded(eta), "ideal_projection_all_inputs_lower": rounded(hit),
                     "ideal_projection_given_success_lower": rounded(hit/eta)})
    target_basis = np.array([[1., 1.], [1., -1.]])/math.sqrt(2)
    plus, minus = [np.outer(s,s) for s in target_basis]
    cosine = 2*math.sqrt(fidelity)-1
    dz = np.diag([cosine+1j*math.sqrt(1-cosine**2), cosine-1j*math.sqrt(1-cosine**2)])
    conditional_phase = np.kron(dz, plus)+np.kron(np.eye(2), minus)
    f_ex, sign_ex = signs_test([math.sqrt(p)*ideal@conditional_phase], ideal)
    assert np.isclose(f_ex, fidelity) and np.isclose(sign_ex[1], 1)
    # Nonuniform survival and nontrivial environment with the actual four basis efficiencies.
    signs_test([math.sqrt(.85)*ideal@np.diag(np.sqrt(efficiency)),
                math.sqrt(.15)*ideal@np.diag(np.sqrt(efficiency)*np.array([1,1,-1,-1]))], ideal)
    alternate = {"process_fidelity": rounded(f_ex), "mean_success": p,
                 "fixed_sign_success_fidelities": [rounded(f) for f in sign_ex]}
    summary = []
    for n in range(2):
        fp = fidelity-n*cfg["fidelity_error"]
        pp = p-n*cfg["mean_error"]
        summary.append({"quoted_errors_subtracted": n, "each_sign_given_success_lower": rounded(2*fp-1),
                        "balanced_per_input_ideal_projection_lower": rounded(pp*fp),
                        "balanced_witness_with_no_pair_score_zero_lower": rounded(pp*(fp-.5))})
    return {"round": data["round"], "old_reference_plus_independent_target": summary,
            "contrasting_signs_with_same_bulk_summary_only": alternate,
            "six_already_correlated_input_path_holdouts": rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    payload=(json.dumps(calculate(), indent=2, allow_nan=False)+"\n").encode()
    out=HERE/"results.json"
    if args.check:
        if out.read_bytes() != payload:
            raise SystemExit("2363 result mismatch")
    else:
        with out.open("xb") as handle:
            handle.write(payload)
    print("2363", hashlib.sha256(payload).hexdigest()[:12])
