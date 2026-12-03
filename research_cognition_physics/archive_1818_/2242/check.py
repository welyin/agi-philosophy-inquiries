"""Reachable sibling histories and exact active-mass contrasts on the same receiver."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from itertools import product
from pathlib import Path


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def inherited(key):
    return json.loads((HERE / CFG[key]).read_bytes())


def rank(rows):
    matrix = [[F(x) for x in row] for row in rows]
    used = 0
    for col in range(len(matrix[0])):
        pivot = next((i for i in range(used, len(matrix)) if matrix[i][col]), None)
        if pivot is None:
            continue
        matrix[used], matrix[pivot] = matrix[pivot], matrix[used]
        scale = matrix[used][col]
        matrix[used] = [x / scale for x in matrix[used]]
        for i in range(len(matrix)):
            if i != used:
                factor = matrix[i][col]
                matrix[i] = [x-factor*y for x, y in zip(matrix[i], matrix[used])]
        used += 1
    return used


def calculate():
    original = inherited("matter_and_stocks")
    rotor = inherited("rotor_and_population")
    seed = inherited("birth_material")
    old = inherited("same_receiver")
    assert inherited("preceding_source")["independent_contrasts"] == 29
    assert "bounds_on_initial_work_for_every_input_at_each_j" in inherited("two_role_calibration")
    assert old["receiver"]["free_dimension_including_gauge_and_unknown_emitter"]["with_training_8"] == 1
    assert set(old["stock"]["work_7_payment_training"]) == {7, 8, 16, 17, 18, 19, 20}
    levels = original["matter_levels"]
    payment = [levels["B_daughter"]-levels["A_daughter"], levels["B_parent"]-levels["A_parent"]]
    radiation = [levels["A_parent"]-levels["A_daughter"], levels["B_parent"]-levels["B_daughter"]]
    kick = rotor["recoil_steps_for_early_and_late"]
    assert payment == [3, 5] and radiation == [6, 8] and kick == [2, -1]
    words4 = seed["actual_four_eight_sixteen_leaf_words"][0]
    # The eight-leaf preparation leaves the opposite named four-leaf word.
    assert words4 == ["0110","1001"]
    assert seed["actual_four_eight_sixteen_leaf_words"][1] == [w+v for w,v in (words4, words4[::-1])]
    gate_yield = F(1, 3)
    assert abs(seed["eight_leaf_pure_singlet_success"]-float(gate_yield)) < 1e-10
    ww, hh = original["work_top"], original["radiation_top"]
    q = F(*original["gibbs_ratio_work"])
    assert q == F(*original["gibbs_ratio_radiation"])
    j_sample = dict(rotor["initial_rotor_weights"])
    prob_j = {j:F(v,sum(j_sample.values())) for j,v in j_sample.items()}
    numer_w = [q**w for w in range(ww+1)]
    numer_h = [q**h for h in range(hh+1)]
    norm = sum(numer_w)*sum(numer_h)
    signed_reached = set()

    def run(word, j, w, h):
        initial_j, initial_w, initial_h = j, w, h
        signed_reached.add(j)
        trace = []
        for bit in map(int, word):
            next_j = j+kick[bit]
            cost = payment[bit]+next_j**2-j*j
            if bit == 0 and h+radiation[bit] > hh:
                break
            if not 0 <= w-cost <= ww:
                break
            j, w = next_j, w-cost
            signed_reached.add(j)
            if bit == 1 and h+radiation[bit] > hh:
                break
            h += radiation[bit]
            trace.append([j, w, h])
            assert j*j-initial_j**2+w-initial_w+h-initial_h == 3*len(trace)
        return trace

    inventories = {}
    for length, words in [(2,["01","10"]), (4,["0110","1001"])]:
        for j in j_sample:
            accepted = []
            exposure = F(0)
            for w,h in product(range(ww+1),range(hh+1)):
                histories = [run(word,j,w,h) for word in words]
                if all(len(path)==length for path in histories):
                    assert histories[0][-1] == histories[1][-1]
                    accepted.append((w,h))
                    exposure += numer_w[w]*numer_h[h]/norm
            entry = {"both_words_inventory_pairs":len(accepted),
                     "conditional_on_rotor_and_material":round(float(exposure),13),
                     "including_named_rotor_and_seed":round(float(exposure*prob_j[j]*gate_yield),13)}
            if accepted:
                ws, hs = zip(*accepted)
                assert len(accepted) == len(set(ws))*len(set(hs))
                entry.update(work_range=[min(ws),max(ws)], receiver_range=[min(hs),max(hs)])
            inventories[f"{length}_leaves_from_{j}"] = entry
    assert sorted(signed_reached) == CFG["expected_signed_rotor_levels_in_declared_protocol"]
    assert abs(inventories["2_leaves_from_0"]["conditional_on_rotor_and_material"]
               -old["stock"]["two_transaction_success_given_j0_good_spin_and_independent_Gibbs_stocks"]) < 1e-11
    traces = {word:run(word,0,20,0) for word in ["0110","1001"]}

    names = CFG["mass_features"]
    def vec(**weights):
        return [weights.get(name,0) for name in names]

    anchor = vec(R1=1,R0=-1)
    emit_B = vec(BP=1,BD=-1)
    pay7 = vec(BD=1,AD=-1,R2=1,R0=-1)
    f2 = vec(BD=2,AP=-2,R1=1,R0=-1)
    f4 = vec(BD=4,AP=-4,R2=1,R0=-1)
    fplus = vec(BD=2,AP=-2,R2=1,R1=-1)
    fminus = vec(**{"BD":2,"AP":-2,"R0":1,"R-1":-1})
    pay8 = vec(**{"BP":1,"AP":-1,"R-2":1,"R-1":-1})
    pay11 = vec(BD=1,AD=-1,R3=1,R1=-1)
    A_emit_after = vec(AD=1,AP=-1)
    rows = [anchor,emit_B,pay7,f2,f4,fminus,pay8,pay11]
    assert [rank(rows[:n]) for n in range(1,9)] == list(range(1,9))
    assert rank([anchor,emit_B,pay7,f2,fplus,fminus,pay8,pay11]) == 8
    assert all(x+y==z for x,y,z in zip(f2,fplus,f4))
    assert all(target==-v7+v4-F(3,2)*v2+F(3,2)*anch
               for target,v7,v4,v2,anch in zip(A_emit_after,pay7,f4,f2,anchor))
    for gauge in ([1]*4+[0]*6,[0]*4+[1]*6):
        assert all(sum(x*y for x,y in zip(row,gauge))==0 for row in rows)
    # These examples pass the inherited checks. Each passes only one of the new totals.
    def test_perturbation(p):
        return [sum(x*y for x,y in zip(row,p)) for row in [anchor,emit_B,pay7,f2,f4]]
    assert test_perturbation(vec(AD=1,R2=1)) == [0,0,0,0,1]
    assert test_perturbation(vec(BD=1,BP=1,AD=-3,R2=-4)) == [0,0,0,2,0]
    # A distorted receiver need not give uniform active mass per energy cell.
    # Exercise the independently reconstructed table correction on mismatched levels.
    work = [3*n+(n%5)**2 for n in range(ww+1)]
    receive = [4*n+(n%7)**2 for n in range(hh+1)]
    c2 = work[1]-work[10]+receive[16]-receive[2]
    c4 = work[0]-work[20]+receive[30]-receive[2]
    c7 = work[9]-work[16]
    c6 = receive[17]-receive[11]
    x, daughter, t1, t2 = -13, 9, 12, 19
    measured2 = 2*x+t1+c2
    measured4 = 4*x+t2+c4
    measured7 = daughter+t2+c7
    adjustment = F(3,2)*(t1+c2)-c4+c7+c6
    measured6 = x-daughter+c6
    assert measured6 == measured4-F(3,2)*measured2-measured7+adjustment
    return {"round":2242,"reachable_signed_j":sorted(signed_reached),
            "inventory_exposure":inventories,"j_work_receiver_histories_from_0_20_0":traces,
            "rank_before_two_full_endpoints":rank(rows[:3]),
            "rank_with_two_full_endpoints":rank(rows[:5]),"rank_after_three_signed_checks":rank(rows),
            "features":names,"unfixed_constants":["all four material populations","all sampled rotor populations"],
            "A_emission_after_minus_before_prediction_from_pay7_F4_F2":[-1,1,-1.5],
            "mass_error_factor_with_anchored_affine_tables":3.5,
            "nonaffine_test_raw_A6_and_table_correction_in_arbitrary_mass_units":
            [measured6,str(adjustment)],
            "unseen_mass_difference_after_zero_training_in_units_of_a":
            {"AP_minus_AD":6,"BP_minus_BD":8,"BD_minus_AD":3,"BP_minus_AP":5,
             "BD_minus_AP":-3,"BP_minus_AD":11},
            "signed_rotor_mass_above_zero_in_units_of_a":{str(j):j*j for j in sorted(signed_reached)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    payload = json.dumps(calculate(),indent=2,ensure_ascii=False)+"\n"
    path = HERE / "results.json"
    if args.check:
        if path.read_bytes() != payload.encode():
            raise SystemExit("2242 results differ")
    else:
        path.write_bytes(payload.encode())
    print("2242 checked",hashlib.sha256(payload.encode()).hexdigest()[:12])
