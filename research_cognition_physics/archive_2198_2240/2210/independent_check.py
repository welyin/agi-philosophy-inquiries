"""Spin exchange inferred from same-sublevel counts for two spin-2 atoms."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def rotation_effects():
    # Construct spin-2 rotations directly, without coupling-coefficient tables.
    mvals = np.arange(-2, 3)
    raising = np.diag(np.sqrt(6 - mvals[:-1]*(mvals[:-1]+1)), k=-1)
    jy = (raising - raising.T)/(2j)
    vals, vecs = np.linalg.eigh(jy)
    effects = [np.zeros((25, 25), complex) for _ in range(3)]
    cosines, weights = np.polynomial.legendre.leggauss(5)
    for z, weight in zip(cosines, weights):
        rotate_y = (vecs * np.exp(-1j * math.acos(z)*vals)) @ vecs.conj().T
        for j in range(9):
            rotate = np.exp(-2j*math.pi*j*mvals/9)[:, None] * rotate_y
            for m, effect in enumerate(effects):
                vector = np.kron(rotate[:, m+2], rotate[:, m+2])
                effect += weight / 18 * np.outer(vector, vector.conj())
    return effects


def test_states():
    basis = np.eye(5)
    symmetric = np.zeros((25, 25))
    dephased = np.zeros((25, 25))
    for m in range(3):
        a = np.kron(basis[2+m], basis[2-m])
        b = np.kron(basis[2-m], basis[2+m])
        vector = (a+b) / np.linalg.norm(a+b)
        symmetric += np.outer(vector, vector) / 3
        dephased += (np.outer(a,a) + np.outer(b,b)) / 6
    assert np.allclose(symmetric.diagonal(), dephased.diagonal())
    return symmetric, dephased


def detector_scores(hit, false_hit):
    # Number expelled is the only recorded variable; no particle labels are needed.
    scores = np.array([false_hit**2, -false_hit*(1-false_hit), (1-false_hit)**2])
    scores /= (hit-false_hit)**2
    for true_targets in range(3):
        x,y = [hit]*true_targets + [false_hit]*(2-true_targets)
        probs = np.array([(1-x)*(1-y), x*(1-y)+(1-x)*y, x*y])
        assert abs(probs @ scores - (true_targets == 2)) < 1e-13
    return scores


def results():
    effects = rotation_effects()
    coeff = np.array([5., 25/3, 5/3])
    swap = np.zeros((25, 25))
    for a in range(5):
        for b in range(5):
            swap[5*a+b, 5*b+a] = 1
    psym = (np.eye(25)+swap)/2
    total = sum(w*e for w,e in zip(coeff,effects))
    assert np.linalg.norm(total-psym) < 2e-13
    hypotheses = {}
    for name, rho in zip(("all_symmetric","order_dephased"),test_states()):
        q = np.array([np.trace(rho@effect).real for effect in effects])
        p = float(np.trace(rho@psym))
        assert abs(coeff @ q - p) < 1e-12
        hypotheses[name] = {"same_m_axis_average":q.tolist(),
                            "symmetric_weight":p,"randomized_single_event":p/15}
    errors = detector_scores(.997, 1-.944)
    gap = hypotheses["all_symmetric"]["randomized_single_event"]
    gap -= hypotheses["order_dephased"]["randomized_single_event"]
    shots = math.ceil(2*(max(errors)-min(errors))**2*math.log(20)/gap**2)
    return {"schema":"2210.independent.v1","rotation_axes":45,
            "population_weights_for_m_0_1_2":coeff.tolist(),
            "hypotheses_same_z_diagonal":hypotheses,
            "single_atom_independent_detector_example":{"scores_0_1_2_expelled":errors.tolist(),
              "hoeffding_shots_5pct_one_sided_simple_hypotheses":shots,
              "equal_randomization_not_required_choose_m_with_weights":(coeff/15).tolist()},
            "published_conditional_number_noise":{"fraction_of_qsn_from_11p9db":10**(-11.9/10),
                "one_width_range":[10**(-12.2/10),10**(-11.6/10)],
                "P1_over_P0_plus_P1_from_equation3":4*.032,
                "instrument_only_same_ratio":4*.034},
            "separable_swap_limit_if_d0_one_third_and_other_same_total_0p01":
                  (math.sqrt(1/3)+2*math.sqrt(.01))**2}


def rounded(obj):
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [rounded(v) for v in obj]
    if isinstance(obj,float):
        return float(format(obj,'.10g'))
    return obj


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    output=json.dumps(rounded(results()),indent=2,sort_keys=True)+"\n"
    target=Path(__file__).with_name("independent_results.json")
    if args.check:
        if target.read_text(encoding="utf-8") != output:
            raise SystemExit("Independent result mismatch")
    else:
        target.write_text(output,encoding="utf-8")
    print("2210 independent",hashlib.sha256(output.encode()).hexdigest()[:12])


if __name__=="__main__":
    main()
