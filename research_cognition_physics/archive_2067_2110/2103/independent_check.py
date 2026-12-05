"""Two uses of a single finite chirality reference and a blind double readout."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SIGNS = (1, -1)
MIRROR = np.diag([1., -1.])
FLIP = np.array([[0., 1.], [1., 0.]])


def rounded(x):
    return round(float(x), 10)


def reference(overlap, s):
    return np.array([math.sqrt((1+overlap)/2), s*math.sqrt((1-overlap)/2)])


def page(d, s):
    return np.array([math.sqrt((1+s*d)/2), math.sqrt((1-s*d)/2)])


def directional_outputs(alpha, d, shared):
    # Both addressed tetrahedra together: eight cube corners, x=±1/sqrt(3).
    corners = np.array(list(itertools.product(SIGNS, repeat=3)))/math.sqrt(3)
    total = 0.
    joint_plus = 0.
    single_sign = 0.
    for source, ch1, ch2 in itertools.product(SIGNS, repeat=3):
        for i, j in itertools.product(range(2), repeat=2):
            if shared and i != j:
                continue
            h1, h2 = SIGNS[i], SIGNS[j]
            page_prob = page(d, source)[i]**2
            if not shared:
                page_prob *= page(d, source)[j]**2
            for n in corners:
                for m in corners:
                    s1 = ch1 * int(np.sign(n[0]))
                    s2 = ch2 * int(np.sign(m[0]))
                    outcome = page_prob * (1+alpha*h1*ch1*n[0])*(1+alpha*h2*ch2*m[0])/(8*8*8)
                    total += outcome
                    joint_plus += outcome * (s1 == s2)
                    single_sign += outcome*source*s1
    assert abs(total-1) < 1e-12
    expected = (1+alpha**2*(1 if shared else d*d)/3)/2
    assert abs(joint_plus-expected) < 1e-12
    assert abs(single_sign-d*alpha/math.sqrt(3)) < 1e-12
    return joint_plus, single_sign


def run():
    parity_even_weight = .9
    alpha = .3813
    d = .4
    kappa = 2*parity_even_weight-1
    residual_overlap = kappa/(1-d*d)
    initial = np.column_stack([reference(kappa,s) for s in SIGNS])
    final = np.column_stack([np.kron(reference(residual_overlap,s),
                                         np.kron(page(d,s),page(d,s))) for s in SIGNS])
    isometry = final @ np.linalg.inv(initial)
    np.testing.assert_allclose(initial.T@initial, final.T@final, atol=1e-13)
    np.testing.assert_allclose(isometry.T@isometry, np.eye(2), atol=1e-13)
    np.testing.assert_allclose(np.kron(MIRROR,np.kron(FLIP,FLIP)) @ isometry,
                               isometry @ MIRROR, atol=1e-13)
    old_joint = initial.T.flatten()/math.sqrt(2)
    new_joint = (np.kron(np.eye(2),isometry)@old_joint).reshape(4,4)
    old_density_after = new_joint @ new_joint.T
    retention = old_joint @ old_density_after @ old_joint
    single_match = np.dot(reference(kappa,1),reference(residual_overlap,1))**2
    assert abs(retention-single_match*(1+(1-d*d))/2) < 1e-13
    # Separate accepted, named-reference-exact branches and one shared even abort.
    eta_named = (1-kappa)/(1-kappa*(1-d*d))
    named_success = np.column_stack([np.kron(reference(kappa,s),np.kron(page(d,s),page(d,s)))
                                     for s in SIGNS])
    accepted_or_failed = np.vstack((math.sqrt(eta_named)*named_success,
                                    math.sqrt(1-eta_named)*np.ones((1,2))))
    np.testing.assert_allclose(accepted_or_failed.T @ accepted_or_failed,
                               initial.T @ initial, atol=1e-13)
    actual_accepted = (np.kron(np.eye(2),named_success @ np.linalg.inv(initial))
                       @ old_joint).reshape(4,4)
    np.testing.assert_allclose(old_joint @ (actual_accepted @ actual_accepted.T) @ old_joint,
                               1-d*d/2, atol=1e-13)

    independent, sign_stat = directional_outputs(alpha,d,False)
    common, other_stat = directional_outputs(alpha,d,True)
    assert abs(sign_stat-other_stat) < 1e-13
    gap = common-independent
    both_succeed = (1+alpha)**-2
    return {
        "source_overlap":rounded(kappa), "mirror_even_population":parity_even_weight,
        "one_use_max_d":rounded(math.sqrt(1-kappa**2)),
        "two_independent_equal_uses_max_d":rounded(math.sqrt(1-kappa)),
        "example_d":d, "actual_residual_overlap":rounded(residual_overlap),
        "conditional_return_fidelity_each_named_pure_reference":rounded(single_match),
        "old_partner_joint_state_fidelity_after_two_programs":rounded(retention),
        "public_two_independent_pages_any_feedback_partner_F_upper":rounded(1-d*d/2),
        "exact_both_named_reference_return_max_equal_preacceptance":rounded(eta_named),
        "equal_preacceptance_08_exact_named_return_two_independent_max_d":
            rounded(math.sqrt((1-kappa)*(1-.8)/(.8*kappa))),
        "single_signed_direction_mean":rounded(sign_stat),
        "both_qualified_direction_agreement_independent":rounded(independent),
        "both_qualified_direction_agreement_shared":rounded(common),
        "qualified_rate_two_2102_contacts_per_prepared_double_trial":rounded(both_succeed),
        "unconditional_agreement_gap_per_prepared_double_trial":rounded(both_succeed*gap),
        "accepted_pairs_for_one_sided_hoeffding_error_at_most_05":math.ceil(2*math.log(20)/gap**2)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(run(),indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if args.check:
        if path.read_bytes() != payload:
            raise SystemExit("finite reference, blind double readout or partner differs")
    else:
        path.write_bytes(payload)
    print("2103 two recipients and one finite material reference",hashlib.sha256(payload).hexdigest()[:12])
