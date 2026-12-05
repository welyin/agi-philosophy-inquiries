"""Finite reusable neutral phase inventories and a two-load comparison."""
import argparse
import cmath
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent


def moment_ensemble(inventory_size, u):
    v = 1-u
    first = u**inventory_size
    second = inventory_size*v*u**(inventory_size-1)
    rest = 1-first-second
    cosine = (rest**2-first**2-second**2)/(2*first*second)
    assert -1 < cosine < 1
    z1 = cmath.exp(1j*math.acos(float(cosine)))
    z2 = -(float(first)+float(second)*z1)/float(rest)
    assert abs(abs(z2)-1) < 1e-12
    ensemble = []
    for word in itertools.product((0, 1), repeat=inventory_size):
        h = sum(word)
        ensemble.append((u**(inventory_size-h)*v**h, [1, z1, z2][min(h,2)]))
    assert sum(p for p,z in ensemble) == 1
    assert abs(sum(float(p)*z for p,z in ensemble)) < 1e-12
    return ensemble


def density(ensemble, target_u):
    """Two labelled outputs see the same phase, with no replacement."""
    v = 1-target_u
    basis = list(itertools.product((0,1),repeat=2))
    rho = [[0j]*4 for _ in basis]
    for probability, phase in ensemble:
        vector = [math.sqrt(float(target_u**(2-sum(w))*v**sum(w)))*phase**sum(w)
                  for w in basis]
        for i in range(4):
            for j in range(4):
                rho[i][j] += float(probability)*vector[i]*vector[j].conjugate()
    return rho


def run():
    u = F(6,7)
    v = 1-u
    n = 5
    pstar = u**n
    ensemble = moment_ensemble(n,u)
    source_rho = density(ensemble,u)
    # The odd SWAP vector is (|01>-|10>)/sqrt(2).
    p_odd_reused = (source_rho[1][1]+source_rho[2][2]-source_rho[1][2]-source_rho[2][1]).real/2
    assert abs(p_odd_reused) < 1e-12
    assert abs(source_rho[0][0]+source_rho[1][1]-float(u)) < 1e-12
    fair_rho = density(ensemble,F(1,2))
    fair_purity = sum(abs(a)**2 for row in fair_rho for a in row)
    lower_purity = pstar**2+(1-pstar)**2/3
    assert float(lower_purity) <= fair_purity
    lower_n = {}
    for m in range(1,7):
        n_min = 0
        while 2**m*u**n_min > 1:
            n_min += 1
        lower_n[str(m)] = n_min
    assert lower_n["1"]==5 and lower_n["2"]==9
    # Orthogonal action of a real pi/2 rotation on one pure neutral inventory.
    omega=(math.sqrt(float(u)),math.sqrt(float(v)))
    rotated=(-omega[1],omega[0])
    assert abs(sum(a*b for a,b in zip(omega,rotated))) < 1e-14
    assert abs(rotated[1]**2-float(u)) < 1e-14
    rational = lambda x: {"fraction":str(x),"value":float(x)}
    return {
        "single_target_physical_contracts":{
            "original_pure_neutral_inventory":"diagonal word phases; word probabilities kept, state can change",
            "mixed_return_extension":"every final history unitary returns the original density; no other environment",
            "outside_word_control":"one pure neutral inventory rotated to orthogonal state by non-diagonal orientation-selective gate",
            "mixed_nonreturning_controlled_rotation":"one spent diagonal inventory also works",
            "bare_energy_transferred_when_H_is_scalar":0},
        "simultaneously_independent_target_bound":{
            "minimum_necessary_inventory_counts_by_m":lower_n,
            "n5_m2_min_trace_distance_on_balanced_tests":rational(pstar-F(1,4)),
            "n5_m2_min_purity_on_balanced_tests":rational(lower_purity),
            "n5_m2_two_run_whole_output_SWAP_plus_excess_at_least":rational((lower_purity-F(1,4))/2),
            "two_m1_fresh_inventories_suffice_at_n":10,
            "prefilter_two_original_targets_to_fair_success":str((2*v)**2)},
        "repeat_same_calibrated_five_with_original_6to1_targets":{
            "per_target_B_probability":str(v),"shared_run_SWAP_odd":0,
            "independent_fresh_fives_SWAP_odd":str(u*v),
            "ideal_independent_runs_with_zero_odd_for_one_sided_5pct":23,
            "zero_odd_probability_in_23_under_fresh_model":float((1-u*v)**23),
            "independent_preparation_assumed_across_experimental_repetitions":True},
        "inventory_spent_if_one_rotation":{
            "per_history_conditional_B_original":str(v),"per_history_conditional_B_rotated":str(u),
            "after_target_6to1_mean_B":str(2*u*v),"mean_B_population_change":str(2*u*v-v),
            "mixed_marginal_trace_distance_given_active_target":str(u-v)},
        "max_word":str(pstar)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.dumps(run(),indent=2,sort_keys=True,ensure_ascii=False)+"\n"
    destination=HERE/"independent_results.json"
    if args.check:
        if destination.read_text(encoding="utf-8-sig")!=data:
            raise SystemExit("2629 independent result mismatch")
    else:
        destination.write_bytes(data.encode("utf-8"))
    print("2629 independent",hashlib.sha256(data.encode("utf-8")).hexdigest()[:12])
