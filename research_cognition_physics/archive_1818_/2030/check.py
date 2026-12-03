"""Test physical two-target depletion and reversal of two independent finite conserved stocks."""
import argparse
from fractions import Fraction as F
import hashlib
from itertools import permutations, product
import json
from math import comb, perm
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def falling(n, r):
    return perm(n, r) if r <= n else 0


def hit(n, k, r):
    return F(falling(k, r), falling(n, r))


def dual_stock(n, m, k, l, r):
    f = hit(n, k, r)*hit(m, l, r)
    rev = hit(n, n-k+r, r)*hit(m, m-l+r, r)
    multiplicity_ratio = F(comb(n, k-r)*comb(m,l-r), comb(n,k)*comb(m,l))
    assert f/rev == multiplicity_ratio
    return f, rev, multiplicity_ratio


def material(cfg):
    src = runpy.run_path(str(HERE/cfg['old_contact']))
    setup = json.loads((HERE/cfg['old_inputs']).read_bytes())
    gate = src['build_contact'](setup)
    # The old matrix stores '+' as bit index 0. The inventory counts use '+'=1.
    for c, a, b in product((0,1), repeat=3):
        def address(values):
            i,j,k = values
            return 4*(1-i)+2*(1-j)+1-k
        original = address((c,a,b))
        final = (a,c,c) if a==b and c!=a else (c,a,b)
        np.testing.assert_allclose(gate[:,original],np.eye(8)[:,address(final)],rtol=0,atol=3e-12)
    return F(setup['A_excited_probability']), F(setup['B_positive_probability'])


def explicit_records(n, m, k, l):
    # Compare two distinct bank words in the same sector; test diagonal and joint
    # coherence of the old state/partner after a declared success and undo.
    a_lists = list(permutations(range(n),2))
    b_lists = list(permutations(range(m),2))
    a_words = (set(range(k)),set(range(k,2*k)))
    assert 2*k <= n
    b_word = set(range(l))
    totals = [0,0,0]
    for b in b_lists:
        if not all(j in b_word for j in b):
            continue
        for a in a_lists:
            effects = [all(i in aw for i in a) for aw in a_words]
            totals[0] += effects[0]
            totals[1] += effects[1]
            totals[2] += effects[0] and effects[1]
    all_lists = len(a_lists)*len(b_lists)
    coeff = [F(t,all_lists) for t in totals]
    assert coeff[0] == coeff[1] and coeff[2] == 0
    success = (coeff[0]+coeff[1])/2
    fidelity = (coeff[0]+coeff[1]+2*coeff[2])/(4*success)
    # Undo the transpositions coherently and project the address pointer back
    # onto its uniform input. On this two-word subspace the Kraus block is scalar.
    returned = np.diag([float(coeff[0]),float(coeff[1])])
    bell = np.array([1,0,0,1])/np.sqrt(2)
    raw_bell = np.kron(returned,np.eye(2)) @ bell
    np.testing.assert_allclose(raw_bell, float(success)*bell, atol=1e-14,rtol=0)
    # On a fixed classical word actually take out two A and two B positives.
    old_a, old_b = a_words[0], b_word
    holes = {0,1}
    remaining_a, remaining_b = old_a-holes, old_b-holes
    macros, micros = 0, 0
    for a in a_lists:
        if set(a) & remaining_a:
            continue
        for b in b_lists:
            if set(b) & remaining_b:
                continue
            macros += 1
            micros += (remaining_a | set(a)) == old_a and (remaining_b | set(b)) == old_b
    return success, fidelity, F(macros,all_lists), F(micros,macros)


def calculate():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    n,m = cfg['energy_cells'],cfg['charge_cells']
    k,l = cfg['energy_count'],cfg['charge_count']
    r = cfg['targets']
    p_a,p_b = material(cfg)
    f1,rev1,ratio1 = dual_stock(n,m,k,l,1)
    f2,rev2,ratio2 = dual_stock(n,m,k,l,r)
    success,fid,macro,micro = explicit_records(n,m,k,l)
    assert r==2 and success==f2 and macro==rev2
    assert micro == F(1,comb(n-k+r,r)*comb(m-l+r,r))
    assert rev2*micro == F(1,comb(n,r)*comb(m,r))
    # Test the joint success effect on every complete word in a small bank.
    for aw, bw in product(product((0,1),repeat=3),repeat=2):
        labels = list(permutations(range(3),2))
        successes = sum(all(aw[i] and bw[j] for i,j in zip(aa,bb))
                        for aa in labels for bb in labels)
        assert F(successes,len(labels)**2)==hit(3,sum(aw),2)*hit(3,sum(bw),2)
    hi = hit(n,k,2)*F(l,m)
    for v in range(m+1):
        assert v*(v-1) <= (m-1)*v
        assert (v-l)*(v-l+1)>=0
    mixed = sum(F(num, m) * hit(n,k,2)*hit(m,z,2)
                for num,z in zip((m-l,l),cfg['alternative_charge_counts']))
    assert mixed == hi
    assert F(k,n)==p_a and F(l,m)==p_b
    single_down_same_preparation = hit(n,n-k,1)*hit(m,m-l,1)
    ready_addr = F(falling(n,2),2**cfg['address_bits_per_ordered_pair'])*F(
        falling(m,2),2**cfg['address_bits_per_ordered_pair'])
    select_K = comb(n,k)*p_a**k*(1-p_a)**(n-k)
    select_L = comb(m,l)*p_b**l*(1-p_b)**(m-l)
    initial = select_K*select_L*(1-p_a)**r*ready_addr
    return {
        'reactant_bank':{'n_A':n,'n_B':m,'K_energy_count':k,'L_charge_count':l},
        'one_new_C':[str(x) for x in (f1,rev1,ratio1)],
        'two_new_Cs':[str(x) for x in (f2,rev2,ratio2)],
        'second_up_given_first_up_distinct_addresses':{
            'fixed_L':str(f2/f1),'zero_or_full_L':str(hi/f1)},
        'ratio_two_over_ratio_one_squared':str(ratio2/ratio1**2),
        'next_finite_step_weight': str(ratio2/ratio1),
        'return_on_forward_products':{
            'original_addresses_restore_two_C_minus': '1',
            'new_addresses_restore_two_C_minus':str(macro),
            'whole_initial_bank_word_given_this_return':str(micro),
            'whole_initial_bank_word_per_new_reverse_attempt':str(macro*micro)},
        'same_one_C_exposures_fixed_or_fluctuating_L':{
            'up':str(f1),'down_from_plus_on_fresh_initial_bank':str(single_down_same_preparation),
            'sharp_two_up_range':[str(f2),str(hi)],'ratio_upper_over_lower':str(hi/f2)},
        'reference_exposures_given_supplied_roles_and_ready_random_words':{
            'thermal_count_K':str(select_K),'charge_count_L':str(select_L),
            'all_target_negative_ancestors':str((1-p_a)**r),
            'accepted_address_lists_one_pass':str(ready_addr),
            'two_consumptions_per_complete_batch':float(initial*f2),
            'then_new_addresses_two_down_per_same_batch':float(initial*f2*ready_addr*rev2)},
        'joint_partner_after_success_flag_and_exact_address_inverse':{
            'bell_overlap_for_two_disjoint_excitation_words':str(fid),
            'partner_marginals': ['1/2','1/2'],
            'additional_coherent_address_return_probability_given_prepared':str(f2**2)}
    }


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    ans=calculate()
    out=json.dumps(ans,indent=2,ensure_ascii=False)+'\n'
    path=HERE/'results.json'
    if args.check:
        if json.loads(path.read_bytes())!=ans:
            raise SystemExit('Stored results differ')
    else:
        path.write_text(out,encoding='utf8')
    print('2030',hashlib.sha256(out.encode()).hexdigest()[:12])
