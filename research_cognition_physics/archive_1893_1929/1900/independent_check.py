"""A returned inherited relation and a newly correlated matter pair must share one cut budget."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])
PHI = np.array([1., 0., 0., 1.]) / np.sqrt(2)


def cat_state(pairs):
    v = np.array(1.)
    for state in pairs:
        v = np.kron(v, state)
    return v


def local_pair_swap(v, source, target, pairs):
    # Layout is (source-A,source-B,target-A,target-B,...).
    axes = list(range(2*pairs))
    for endpoint in (0,1):
        left, right = 2*source+endpoint, 2*target+endpoint
        axes[left], axes[right] = axes[right], axes[left]
    return v.reshape([2]*(2*pairs)).transpose(axes).reshape(-1)


def pair_fidelity(v, index, pairs):
    psi = v.reshape([4]*pairs)
    projection = np.tensordot(PHI, psi, axes=(0,index))
    return float(np.sum(abs(projection)**2))


def run():
    old = json.loads((HERE.parent/'../archive_1855_1892/1889'/'results.json').read_bytes())
    tr = (5/9)**3*16/27
    assert abs(tr-old['fixed_three_input_attempts_usable_bell'])<1e-10
    # Multiplicity representation of three physical transpositions (reflections).
    axes = [Z, (-Z+np.sqrt(3)*X)/2, (-Z-np.sqrt(3)*X)/2]
    mismatch = sum((np.eye(4)-np.kron(a,a))/2 for a in axes)/3
    spectra = np.linalg.eigvalsh(mismatch)
    np.testing.assert_allclose(spectra,[0,.5,.5,1.],atol=1e-14)
    target_cost = sum((np.eye(4)-np.kron(a,a))/2 for a in (X,Z))
    np.testing.assert_allclose(np.linalg.eigvalsh(target_cost),[0,1,1,2],atol=1e-14)
    P = np.outer(PHI,PHI)
    # Simultaneous lower bound is valid for correlated old and new registers.
    H = 2*np.kron(mismatch,np.eye(4))+np.kron(np.eye(4),target_cost)
    assert np.linalg.eigvalsh(H - (np.eye(16)-np.kron(P,P))).min()>-1e-12
    blank = np.array([1.,0.,0.,0.])
    spent = local_pair_swap(cat_state([PHI,blank]),0,1,2)
    returned = [pair_fidelity(spent,i,2) for i in (0,1)]
    np.testing.assert_allclose(returned,[.5,1.])
    secret = local_pair_swap(cat_state([PHI,blank,PHI]),2,1,3)
    secret_out = [pair_fidelity(secret,i,3) for i in range(3)]
    np.testing.assert_allclose(secret_out,[1,1,.5])
    # Tight Schmidt-number-2 bound in dimension 4: a product target word 00
    # and the intact resource attain overlap squared 1/2.
    np.testing.assert_allclose(abs(np.vdot(cat_state([PHI,PHI]),spent))**2,.5)
    # Five independently assigned setting pairs. Illustrative measured counts.
    counts = [125,150,175,200,180]
    trials = 10000
    alpha = .01
    sys_each = .005
    inflation = math.sqrt(math.log(5/alpha)/(2*trials))+sys_each
    upper = np.asarray(counts)/trials + inflation
    joint = 1-2*upper[:3].mean()-sum(upper[3:])
    accepted_fraction_min = .25
    bad_all_offers = .01
    limit = .5+bad_all_offers/(2*accepted_fraction_min)
    assert joint>limit
    return {"inherited_pair":{"source_yield_per_three_ready_trials":round(tr,11),
                "mixed_irrep_physical_dimension":8,"multiplicity":2,
                "mean_old_mismatch_eigenvalues":[round(float(k),8) for k in spectra]},
            "swapped_old_new_bell_fidelities":[round(a,8) for a in returned],
            "with_one_additional_hidden_pair_old_new_hidden":[round(a,8) for a in secret_out],
            "finite_witness":{"illustrative_counts_in_five_settings":counts,"accepted_per_setting":trials,
                "simultaneous_statistics_failure_bound":alpha,
                "per_setting_systematic_bound":sys_each,"joint_fidelity_lower":round(joint,9),
                "preflag_contaminated_fraction_upper":bad_all_offers,
                "common_acceptance_fraction_lower":accepted_fraction_min,
                "classically_connected_rank_two_ceiling":limit,
                "excess":round(joint-limit,9)}}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    obj=run()
    body=json.dumps(obj,indent=2)+'\n'
    file=HERE/'independent_results.json'
    if p.parse_args().check:
        assert obj==json.loads(file.read_bytes())
    else:
        file.write_text(body,encoding='utf8')
    print('1900 inherited stock',hashlib.sha256(body.encode()).hexdigest()[:12])
