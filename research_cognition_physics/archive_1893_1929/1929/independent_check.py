"""Two real pair emissions, finite level accounting, and an order exchange readout."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
P, A, B = range(3)
LEVELS = 5
PAIR_ENERGY = np.array([6, 4, 6])
BATTERY = 2*np.arange(LEVELS)


def close(first, second):
    np.testing.assert_allclose(first, second, atol=2e-12, rtol=0)


def emission(alpha, beta):
    """Reversible completion on each disjoint, exactly degenerate input block."""
    result = np.eye(3*LEVELS, dtype=complex)
    for n in range(LEVELS-1):
        idx = [P*LEVELS+n, A*LEVELS+n+1, B*LEVELS+n]
        target = np.array([0, 2*np.exp(1j*alpha[n]), -np.exp(1j*beta[n])])/math.sqrt(5)
        difference = np.array([1,0,0])-target
        result[np.ix_(idx,idx)] -= np.outer(difference, difference.conj())
    total_energy = (PAIR_ENERGY[:,None]+BATTERY[None,:]).ravel()
    close(result.conj().T@result, np.eye(3*LEVELS))
    close(result*(total_energy[:,None]-total_energy[None,:]), 0)
    return result


def two_calls(alpha,beta,bank):
    gate = emission(alpha,beta).reshape(3,LEVELS,3,LEVELS)
    first = np.einsum("imn,n->im",gate[:,:,P,:],bank)
    return np.einsum("jkn,in->ijk",gate[:,:,P,:],first)


def middle_results(state):
    path = np.stack([state[A,B],state[B,A]]).reshape(2,-1)
    raw = path@path.conj().T
    accept = np.trace(raw).real
    close(accept, 8/25)
    return raw/accept


def r(number):
    return round(float(number),12)


def complex_parts(number):
    return [r(number.real),r(number.imag)]


def execute():
    zero = np.zeros(LEVELS)
    first_level = np.eye(LEVELS)[0]
    common = two_calls(zero,zero,first_level)
    close(np.sum(np.abs(common)**2,axis=2)[1:,1:], np.array([[16,4],[4,1]])/25)
    # One changed, physically real conditional phase at battery level one only.
    beta = np.array([0,np.pi,0.31,-0.18,0.])
    original_gate = emission(zero,zero)
    altered_gate = emission(zero,beta)
    close(original_gate[:,P*LEVELS],altered_gate[:,P*LEVELS])
    changed = two_calls(zero,beta,first_level)
    common_visibility = 2*middle_results(common)[0,1]
    changed_visibility = 2*middle_results(changed)[0,1]
    close([common_visibility,changed_visibility],[1,-1])
    # Explicit superposition of starting levels, arbitrary independent A phases.
    bank = np.array([np.sqrt(0.2),0.5j,np.sqrt(0.55)*np.exp(0.37j),0,0])
    alpha = np.array([1.1,-0.2,0.6,0.13,0])
    result = two_calls(alpha,beta,bank)
    visibility = 2*middle_results(result)[0,1]
    predicted = sum(abs(bank[n])**2*np.exp(1j*(beta[n+1]-beta[n]))
                    for n in range(LEVELS-2))
    close(visibility,predicted)
    close(np.sum(np.abs(result)**2),1)
    # Each independent parent uses a separate, identically prepared bank.
    single = original_gate[:,P*LEVELS].reshape(3,LEVELS)
    separate = np.einsum("in,jm->ijnm",single,single)
    separate_middle = middle_results(separate)
    close(separate_middle, np.eye(2)/2)
    after_parity = []
    for sign in (1,-1):
        tag = np.zeros((LEVELS,LEVELS))
        tag[1,0],tag[0,1] = 1/math.sqrt(2),sign/math.sqrt(2)
        branch = np.einsum("ijnm,nm->ij",separate,tag)
        vec = np.array([branch[A,B],branch[B,A]])
        prob = np.vdot(vec,vec).real
        contrast = 2*vec[0]*vec[1].conjugate()/prob
        close([prob,contrast],[4/25,sign])
        after_parity.append([r(prob),r(contrast.real)])
    # Populate each colour singlet, verify actual full-slot permutations at both ends.
    # Single occupied address has species, then colour. Fermionic swaps on the two
    # singly occupied slots each carry the same common sign, so their product is +.
    singlets = np.zeros((2,6,6))
    for species in range(2):
        for colour in range(3):
            loc = 3*species+colour
            singlets[species,loc,loc] = 1/math.sqrt(3)
    ab = np.einsum("ik,jl->ijkl",*singlets)
    ba = np.einsum("ik,jl->ijkl",singlets[1],singlets[0])
    close(ab.transpose(1,0,3,2),ba)
    close(np.vdot(ab,ba),0)
    q = np.array([2]*3+[-1]*3)
    pos_total = q[:,None,None,None]+q[None,:,None,None]
    neg_total = -q[None,None,:,None]-q[None,None,None,:]
    for order in (ab,ba):
        close(pos_total*order,order)
        close(neg_total*order,-order)
    return {
        "all_born_words_AA_AB_BA_BB_probabilities":[r(v/25) for v in (16,4,4,1)],
        "one_of_each_rate":r(8/25),
        "mean_parent_excitations_per_accepted_block_independent_restarts":r(25/4),
        "right_and_left_fixed_charges_in_thirds_in_particle_antiparticle_order":[1,-1],
        "shared_ground_battery_order_visibility":complex_parts(common_visibility),
        "same_full_single_call_column_at_ground_but_second_phase_changed":complex_parts(changed_visibility),
        "mixed_level_witness_order_visibility_real_imag":complex_parts(visibility),
        "separate_banks_unread_order_visibility":complex_parts(2*separate_middle[0,1]),
        "separate_banks_coherent_parity_reception_raw_probability_contrast":after_parity,
        "minimum_independent_raw_blocks_for_dephased_model_to_give_negative_with_99_percent":
            math.ceil(math.log(0.01)/math.log(1-4/25))
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=execute()
    path=HERE/"independent_results.json"
    wire=json.dumps(data,indent=2)+"\n"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8"))==data
    else:
        path.write_text(wire,encoding="utf8")
    print("1929 independent",hashlib.sha256(wire.encode()).hexdigest()[:12])
