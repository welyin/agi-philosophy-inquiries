"""Route six named outputs using scalar measurements on the registered four-spin code."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def matrix_sqrt(op):
    vals, vecs = np.linalg.eigh(op)
    vals[abs(vals)<1e-13] = 0
    return (vecs*np.sqrt(np.maximum(vals, 0))) @ vecs.conj().T


def close(a, b):
    np.testing.assert_allclose(a, b, atol=3e-12)


def pure_density(v):
    return np.outer(v, v.conj())


def ready_material():
    spec = spec_from_file_location("four_leaf_spin", HERE.parent/"../archive_2198_2240/2229"/"check.py")
    source = module_from_spec(spec)
    spec.loader.exec_module(source)
    return source.material()


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    code, (s12,s23) = ready_material()
    eye = np.eye(2)
    q = code.T @ s12 @ code
    p = code.T @ s23 @ code
    x = (2*p+q)/np.sqrt(3)
    close(x@x, eye)
    close(x@q+q@x, 0)
    edges = list(combinations(range(4), 2))
    effects = {}
    for e in edges:
        bits = sum(2**(3-site) for site in e)
        row = code[bits]
        s_e = np.swapaxes(code.reshape(2,2,2,2,2), *e).reshape(16,2)
        effects[e] = pure_density(row)
        close(effects[e], (eye + code.T@s_e)/6)
    cls = [(0,1), (1,2), (0,2)]
    trine = [3*effects[e] for e in cls]
    close(sum(trine), 1.5*eye)
    # On four spin-1/2 sites J^2/hbar^2 = sum of the six full transpositions.
    basis = np.eye(16)
    casimir = sum(np.swapaxes(basis.reshape(2,2,2,2,16), *e).reshape(16,16) for e in edges)
    eig, unitary = np.linalg.eigh(casimir)
    magnetic_retest = []
    for j in (0,1,2):
        block = unitary[:,abs(eig-j*(j+1))<1e-11]
        pr_word = (block@block.conj().T)[12,12].real
        magnetic_retest.append(pr_word/(2*j+1))
    close(magnetic_retest, [1/3,1/6,1/30])
    triples = []
    for eta in [1., cfg["strength"]]:
        grouped = [(eye+eta*(2*t-eye))/3 for t in trine]
        left = matrix_sqrt(eye-grouped[0])
        conditional = np.linalg.inv(left) @ grouped[1] @ np.linalg.inv(left)
        close(conditional, (eye+np.sqrt(3)*eta/np.sqrt(4-eta**2)*x)/2)
        if eta==1:
            close(conditional@conditional, conditional)
            close(matrix_sqrt(grouped[0]), np.sqrt(2/3)*trine[0])
        first = matrix_sqrt(grouped[0])
        raw = [first, matrix_sqrt(conditional)@left, matrix_sqrt(eye-conditional)@left]
        for branch, e in zip(raw, grouped):
            close(branch.conj().T@branch, e)
            u, singular, vh = np.linalg.svd(branch)
            corrected = (u@vh).conj().T@branch
            close(corrected, matrix_sqrt(e))
        triples.append({"strength":eta,
                "first_class_event_eigenvalues":np.linalg.eigvalsh(grouped[0]).round(12).tolist(),
                "second_test_event_eigenvalues":np.linalg.eigvalsh(conditional).round(12).tolist()})

    eta = cfg["strength"]
    bell = np.eye(2).reshape(-1)/np.sqrt(2)
    cert = []
    for t in trine:
        k = matrix_sqrt((eye+eta*(2*t-eye))/6)
        state = np.kron(k,eye)@bell
        p_edge = np.vdot(state,state).real
        close(p_edge, 1/6)
        target = pure_density(state)/p_edge
        dephased = sum(np.kron(v,eye)@target@np.kron(v,eye) for v in (t,eye-t))
        close(np.trace(target.reshape(2,2,2,2),axis1=0,axis2=2),
              np.trace(dephased.reshape(2,2,2,2),axis1=0,axis2=2))
        _, basis = np.linalg.eigh(t)
        transverse = np.outer(basis[:,0],basis[:,1])+np.outer(basis[:,1],basis[:,0])
        prod = np.kron(transverse,transverse.conj())
        cert.append([np.trace(target@dephased).real, np.trace(prod@target).real,
                     np.trace(prod@dephased).real])
    close(cert, np.tile([(1+eta**2)/2,np.sqrt(1-eta*eta),0], (3,1)))
    # Two true original singlets form code[:,0]. Use the other real exchange for a fair page.
    raw_coin = code[:,0]*np.sqrt(1/3)-1j*(s23@code[:,0])*np.sqrt(2/3)
    results = [np.vdot(raw_coin, (raw_coin+sgn*(s12@raw_coin))/2).real for sgn in (-1,1)]
    close(results,[.5,.5])
    return {"round":2282, "classes_one_based":[[i+1,j+1] for i,j in cls],
            "invariant_output_same_word_retest_maxima_at_J_0_1_2":["1/3","1/6","1/30"],
            "sequential_measurements":triples,
            "logical_unknown_projective_only_best_unbiased_yield":"1/2",
            "scalar_weak_flag_then_projective_yield":"1",
            "classical_address_yield_after_original_5_over_36_supply":["5/72","5/36"],
            "genuine_singlet_pair_pair_miscible_coin":np.round(results,12).tolist(),
            "old_partner_conditional_validation":{"perfect":1.0,"dephased_best":round(cert[0][0],12),
               "local_transverse_product_genuine_and_counterfeit":np.round(cert[0][1:],12).tolist(),
               "probability_of_each_label_at_a_Bell_input":"1/6"}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    output=(json.dumps(run(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        if path.read_bytes()!=output:
            raise SystemExit("2282 independent data mismatch")
    else:
        path.write_bytes(output)
    print("2282 independent",sha256(output).hexdigest()[:12])
