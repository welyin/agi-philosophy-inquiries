"""Three-source conditional records with a finite reference for collective flux mod 3."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "independent_results.json"
WORDS = np.array(list(itertools.product((1, 2), repeat=3)))
CHARGES = WORDS.sum(axis=1)%3


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-12, rtol=0)


def number(x):
    v = round(float(np.real(x)), 11)
    return v if v else 0.


def raw_flagged():
    source = runpy.run_path(str(HERE.parent / "1836/check.py"))
    gamma, live, native, h, t, _, _ = source["prep"]()
    sigma = np.diag([.25, .25, .1, .1, .1, .1, .1])
    u = native["unitary"](h, 2*t)
    rows = []
    for sign in (-1, 1):
        rho = np.kron(gamma+sign*(live-gamma), sigma)
        final = (u@rho@u.conj().T).reshape(3,7,3,7)
        conditional = np.trace(final[1:,2:,1:,2:], axis1=1, axis2=3)
        close(conditional, np.array([[1,sign],[sign,1]])/9)
        rows.append(conditional/(2/9))
    return rows


def product_three(x):
    return np.kron(np.kron(x,x),x)


def norm_tv(hermitian):
    return np.sum(abs(np.linalg.eigvalsh(hermitian)))/2


def invariant_difference(delta, charges):
    return np.where(charges[:,None]==charges[None,:],delta,0)


def audit_reference(delta, weights):
    vec = np.sqrt(weights)*np.exp(1j*np.array([0.,.56,-.7]))
    ref = np.outer(vec, vec.conj())
    total = (CHARGES[:,None]+np.arange(3)[None,:]).ravel()%3
    actual = norm_tv(invariant_difference(np.kron(delta,ref),total))
    classical = norm_tv(invariant_difference(np.kron(delta,np.diag(weights)),total))
    formula = 0.
    for t in range(3):
        for q in (1,2):
            a, b = weights[t], weights[(t-q)%3]
            formula += (b+math.sqrt(b*b+3*a*b))/8
    close(actual, formula)
    close(classical,.5)
    return actual,classical


def run():
    rows = raw_flagged()
    shared = sum(map(product_three,rows))/2
    iid = product_three(sum(rows)/2)
    close(iid,np.eye(8)/8)
    diff = shared-iid
    close(norm_tv(diff), .75)
    charge0 = CHARGES==0
    close(diff[np.ix_(charge0,charge0)], np.zeros((2,2)))
    local = np.all(WORDS[:,None,:]==WORDS[None,:,:],axis=2)
    close(np.where(local,diff,0),0)
    collected = invariant_difference(diff,CHARGES)
    close(norm_tv(collected),.5)
    positive = np.zeros((8,8))
    for q in (1,2):
        ind = CHARGES==q
        positive[np.ix_(ind,ind)] = np.ones((3,3))/3
        close(np.linalg.eigvalsh(collected[np.ix_(ind,ind)]),[-1/8,-1/8,2/8])
    probs = [np.trace(positive@state).real for state in (iid,shared)]
    close(probs,[1/4,3/4])
    marker = (2/9)**3
    named = shared*2
    close(named@named, named)
    old_probability = [np.trace(named@state).real for state in (iid,shared)]
    close(old_probability,[1/4,1])

    rows_out = []
    for weights in ([1.,0.,0.],[.5,.5,0.],[.8,.2,0.],[.7,.2,.1],[1/3]*3):
        tv, classical = audit_reference(diff,weights)
        rows_out.append({"charge_populations":weights, "best_conditional_difference":number(tv),
                         "joint_difference_with_original_flags":number(tv*marker),
                         "dephased_same_reference_difference":number(classical)})
    for i in range(17):
        for j in range(17-i):
            weights = np.array([i,j,16-i-j])/16
            tv,_ = audit_reference(diff,weights)
            assert tv <= (.625 if np.min(weights)==0 else .75)+1e-12
    close([rows_out[i]["best_conditional_difference"] for i in (0,1,4)],[.5,.625,.75])

    # A balanced, coherent charge register can support the full previously named reader.
    # Write the real words into an 8-dimensional neutral material basis before rotating it.
    # Each column shifts the ancillary flux by the input charge, preserving total charge.
    joint = np.zeros((24,24))
    for z,q in enumerate(CHARGES):
        for r in range(3):
            joint[3*z+(r+q)%3,3*z+r]=1.
    charge_in = (CHARGES[:,None]+np.arange(3)).ravel()%3
    charge_out = np.tile(np.arange(3),8)
    close(joint*charge_in[None,:],joint*charge_out[:,None])
    close(joint.T@joint,np.eye(24))
    phase_ref = np.ones((3,1))/math.sqrt(3)
    close(joint@np.kron(np.eye(8),phase_ref),np.kron(np.eye(8),phase_ref))
    return {"three_six_flag_and_all_excited_probability":number(marker),
            "locked_total_flux_source_block_dimensions":[int(np.sum(CHARGES==q)) for q in range(3)],
            "neutral_output_reset_without_flux_receipt_difference":0.,
            "independently_locked_fluxes_without_phase_reference_difference":0.,
            "collective_charge_receipts_without_phase_reference_Dirac_probabilities":
                [number(value) for value in probs],
            "original_unrestricted_Dirac_conditional_probabilities":[number(p) for p in old_probability],
            "sharp_maximal_inclusive_contrasts_for_pure_reference_support_1_2_3":
                ["4/729","5/729","6/729"],
            "arbitrary_pure_references":rows_out,
            "phase_reference_simplex_checks":153, "balanced_ancilla_return_checked_for_all_8_inputs":True}


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run()
    if args.check:
        if json.loads(OUTPUT.read_bytes())!=result:
            raise ValueError("Independent results changed")
        print("1840 independent PASS",hashlib.sha256(OUTPUT.read_bytes()).hexdigest()[:12])
    else:
        OUTPUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
