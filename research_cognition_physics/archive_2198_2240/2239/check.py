"""Exact finite-rank and physical-stock audits for the rerouted receiver."""

import argparse
from fractions import Fraction as F
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
LOW = [6*b+i for b in range(5) for i in range(3)]
WORK_TRAIN = [7, 8, 16, 17, 18, 19, 20]


def load_program(path):
    spec = spec_from_file_location("archived_heat_body", HERE/path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pivots(rows):
    """Pick independent original rows in the registered order using exact arithmetic."""
    basis = {}
    selected = []
    for idx, row in enumerate(rows):
        rem = list(map(F, row))
        for col, vec in sorted(basis.items()):
            scale = rem[col]
            rem = [a-scale*b for a, b in zip(rem, vec)]
        col = next((i for i, a in enumerate(rem) if a), None)
        if col is not None:
            scale = rem[col]
            basis[col] = [a/scale for a in rem]
            selected.append(idx)
    return selected


def inverse(matrix):
    size = len(matrix)
    augmented = [list(map(F,row))+[F(i==j) for j in range(size)] for i,row in enumerate(matrix)]
    for col in range(size):
        pivot = next(i for i in range(col,size) if augmented[i][col])
        augmented[col],augmented[pivot] = augmented[pivot],augmented[col]
        norm = augmented[col][col]
        augmented[col] = [a/norm for a in augmented[col]]
        for i, row in enumerate(augmented):
            if i != col:
                coeff = row[col]
                augmented[i] = [a-coeff*b for a,b in zip(row,augmented[col])]
    return [row[size:] for row in augmented]


def times(row, mat):
    return [sum(a*b for a,b in zip(row, col)) for col in zip(*mat)]


def sub(left, right):
    return [a-b for a,b in zip(left,right)]


def point(n):
    comp = 3*(n//6)+n%3 if n<30 else 15+n-30
    # Anchor X(0)=0. The final free coordinate is u_8-8a.
    x = [int(comp==i) for i in range(1,18)]+[0]
    e = [int(n==h+3) for h in LOW]
    return x,e


def edge(n,d,emitter=False):
    x2,e2 = point(n+d)
    x1,e1 = point(n)
    row = sub(x2,x1)
    row[-1] = -int(emitter)
    return row,sub(e2,e1)


def certified_design():
    full = [edge(n,8,True) for n in range(25)]
    train = pivots([x for x,_ in full])
    held = sorted(set(range(25))-set(train))
    assert len(train)==18 and set([22,23,24])<=set(train)
    mat = [full[i][0] for i in train]
    emat = [full[i][1] for i in train]
    inv = inverse(mat)

    def weights(target):
        x,e = target
        p = times(x,inv)
        q = sub(e,times(p,emat))
        assert times(p,mat)==x
        assert sub(e,times(p,emat))==q
        return p,q

    def bound(target):
        p,q = weights(target)
        u,v = sum(map(abs,p)),sum(map(abs,q))
        return [str(u), str(v), str(u+v)]

    totals = {}
    targets = {
        "held_8_whole_comparison": [(n,full[n]) for n in held],
        "receiver_offset_from_level_0": [(n,point(n)) for n in range(33)],
        "receiver_6_gain_minus_6a": [(n,edge(n,6)) for n in range(27)],
        "u8_minus_8a": [(0,([0]*17+[1],[0]*15))]
    }
    for kind, rows in targets.items():
        table = [(n,bound(t)) for n,t in rows]
        winner = max(table,key=lambda x:F(x[1][-1]))
        totals[kind] = {"index_with_largest_equal_error_bound":winner[0],
                        "bounds_at_that_index_8_3_sum":winner[1]}
    p20,q20 = weights(full[20])
    weight8 = {str(n):int(a) for n,a in zip(train,p20) if a}
    weight3 = {str(h):int(a) for h,a in zip(LOW,q20) if a}
    assert weight8=={"1":1,"4":-1,"6":1,"12":-1,"17":1}
    assert weight3=={"1":-1,"6":-1,"14":1,"25":1}
    six = [edge(n,6,True)[0] for n in range(27)]
    assert len(pivots(six))==15
    # Exact 6-only counterfamily, including the last three singleton levels.
    a,u6 = 2,17
    c = [0,1,8]
    h6 = [u6*(n//6)+c[n%3]+3*a*int(n%6>=3) for n in range(33)]
    assert all(h6[n+3]-h6[n]==3*a for n in LOW)
    assert all(h6[n+6]-h6[n]==u6 for n in range(27))
    shifts = [h6[n+8]-h6[n] for n in range(25)]
    e = [int(n==32) for n in range(33)]
    assert all(e[n]==e[n+3] for n in LOW)
    assert [n for n in range(25) if e[n]!=e[n+8]]==[24]
    return {"training_8_lower_levels":train, "held_8_lower_levels":held,
            "free_dimension_including_gauge_and_unknown_emitter":
                {"old":19,"with_all_6_only":19-len(pivots(six)),"with_training_8":19-len(train)},
            "deterministic_error_coefficients":totals,
            "held_20_weights":{"eight_step_comparisons":weight8,"three_step_residuals":weight3},
            "counterexample_6_only":{"a":a,"u6":u6,"residue_baselines":c,
                                      "observed_8_gains":sorted(set(shifts))}}


def audit_stock():
    old = load_program(CFG["transaction_program"])
    tree = old.TREE
    assert old.TOP==CFG["receiver_top"] and old.ACTIVE==30 and tree.THERMAL["work_top"]==20
    assert (tree.EMIT,tree.PAY,tree.KICKS)==((6,8),(3,5),[2,-1])
    assert tree.word(1,0)==[0,1] and tree.word(1,1)==[1,0]
    assert LOW==[h for h in range(33) if len(old.contact(2,h,0))==2]
    assert [h+3 for h in LOW]==[h for h in range(33) if len(old.contact(-1,h,0))==2]
    single = [set(),set()]
    both = [set(),set()]
    seeds = [set(),set()]
    read_starts = [set(),set()]
    wpay = set()
    for h in range(33):
        for w in range(21):
            for role in (0,1):
                ok,j,b,r,m = old.transaction(role,0,w,h)
                actual = tree.trace_steps([role],0,w,h,0)
                assert ok==(actual is not None)==(w>=(7,6)[role] and h+tree.EMIT[role]<=32)
                if ok:
                    assert actual==(j,b,r) and m==tree.LEVEL["B_daughter"]
                    single[role].add(h)
                    if role==0:
                        wpay.add(w)
                letters = tree.word(1,role)
                completed = tree.trace_steps(letters,0,w,h,0)
                assert (completed is not None)==(w>=9 and h<=18)
                if completed is not None:
                    ok2,j2,b2,r2,_ = old.transaction(1-role,j,b,r)
                    assert ok2 and completed==(j2,b2,r2)==(1,w-9,h+14)
                    seeds[role].add((w,h))
                    read_starts[role].add(h if role==1 else r)
                    both[role].add(h)
                    both[1-role].add(r)
    assert single==both==[set(range(27)),set(range(25))]
    assert read_starts==[set(range(6,25)),set(range(19))]
    assert wpay==set(range(7,21)) and len(seeds[0])==len(seeds[1])==228
    # Spin prep 1/3 and j=0 1/2 only when using the quoted independent raw stocks.
    work = old.gibbs(20,F(4,5))
    heat = old.gibbs(32,F(4,5))
    p = sum(work[9:])*sum(heat[:19])
    return {"single_receiving_input_ranges":{"6":[0,26],"8":[0,24]},
            "two_transactions_joint_initial_states_per_known_root":len(seeds[0]),
            "two_transaction_final_j_work_offset_receiver_offset":[1,-9,14],
            "8_preceding_range_given_word_01":[min(read_starts[0]),max(read_starts[0])],
            "8_preceding_range_given_word_10":[min(read_starts[1]),max(read_starts[1])],
            "two_transaction_success_given_j0_good_spin_and_independent_Gibbs_stocks":round(float(p),12),
            "two_transaction_fraction_including_1_over_3_and_1_over_2":round(float(p/6),12),
            "work_7_payment_training":WORK_TRAIN,"held_work_lower_results_indexed_by_initial_stock":list(range(9,16))}


def work_design():
    # Coordinates are the odd offset, five free high levels and the unknown 7-gap.
    def point_w(w):
        return [int(w<16 and w%2==1)]+[int(w==v) for v in range(16,21)]+[0]
    rows = {}
    for w in range(7,21):
        row = sub(point_w(w),point_w(w-7))
        row[-1] = -1
        rows[w] = row
    selected = [rows[w] for w in WORK_TRAIN]
    inv = inverse(selected)
    assert len(pivots(selected))==7
    for w in range(9,16):
        weights = times(rows[w],inv)
        assert weights==[F(w%2),F(1-w%2)]+[0]*5
    return {"rank":7,"actual_held_parity_rule":"odd w copies 7; even w copies 8"}


def run():
    prior = json.loads((HERE/CFG["prior_space_comparisons"]).read_bytes())
    assert prior["contrasts"]==300 and prior["independent_contrasts"]==29
    assert prior["thermal_components_including_dormant"]==18 and prior["low_heat_bins"]==LOW
    assert prior["dormant"]==[30,31,32]
    return {"round":2239,"stock":audit_stock(),"receiver":certified_design(),"work":work_design()}


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result = json.dumps(run(),ensure_ascii=False,indent=2)+"\n"
    path = HERE/"results.json"
    if parser.parse_args().check:
        if result!=path.read_text(encoding="utf-8"):
            raise SystemExit("2239 result mismatch")
    else:
        path.write_bytes(result.encode("utf-8"))
    print("2239 verified",hashlib.sha256(result.encode("utf-8")).hexdigest()[:12])
