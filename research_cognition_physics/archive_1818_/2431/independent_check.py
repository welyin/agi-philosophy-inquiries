"""Finite-address resonant collisions in the actual four-occupancy-source hybrid."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, permutations
from math import comb
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def physical():
    states = [sum(1 << i for i in subset) for subset in combinations(range(4),2)]
    def permutation(p):
        images = [sum(1 << p[i] for i in range(4) if x & (1 << i)) for x in states]
        return np.eye(6)[:,[states.index(x) for x in images]]
    pair_singlets = {}
    for i,j in combinations(range(4),2):
        p = list(range(4))
        p[i],p[j] = p[j],p[i]
        pair_singlets[i,j] = (np.eye(6)-permutation(p))/2
    h = sum(pair_singlets.values())  # in Delta; costs j=0,1,2 are 3,2,0
    energy, columns = np.linalg.eigh(h)
    projectors = [columns[:,np.isclose(energy,level)] @ columns[:,np.isclose(energy,level)].T
                  for level in (3,2,0)]
    p0,p1,p2 = projectors
    assert [round(np.trace(p)) for p in projectors] == [2,3,1]
    singlet_pair = pair_singlets[0,1] @ pair_singlets[2,3]
    assert np.isclose(np.trace(singlet_pair),1)
    install = [permutation(list(order)) for order in permutations(range(4))]
    assert np.allclose(sum(u@singlet_pair@u.T for u in install)/24,p0/2)
    bright,upper = [],[]
    for i in range(4):
        local=np.diag([1 if x & (1 << i) else -1 for x in states])
        a,b=p1@local@p0,p1@local@p2
        assert np.allclose(a.T@a,p0) and np.allclose(b.T@b,p2)
        assert np.allclose(a.T@b,0) and np.allclose(a@a.T+b@b.T,p1)
        bright.append(a)
        upper.append(b)
    chosen=[upper[j].T@bright[0] for j in range(4)]
    pure=[float(np.trace(op@singlet_pair@op.T)) for op in chosen]
    mixed=[float(np.trace(op@(p0/2)@op.T)) for op in chosen]
    assert np.allclose(pure,[0,0,2/3,2/3])
    assert np.allclose(mixed,[0,4/9,4/9,4/9])
    # Check that the register exchange in every addressed collision commutes
    # with the *bare* body plus the actual one or two reservoir slots.
    for slots, mapping in ((1,bright[0]),(2,upper[0].T)):
        d=2**slots
        raising=np.zeros((d,d)); raising[-1,0]=1
        g=np.kron(mapping,raising)
        g+=g.T.copy()
        total=np.kron(h,np.eye(d))+np.kron(np.eye(6),np.diag([i.bit_count() for i in range(d)]))
        assert np.allclose(total@g,g@total) and np.allclose(g@g@g,g)
        u=np.eye(6*d)-g@g-1j*g
        assert np.allclose(u.conj().T@u,np.eye(6*d))
    return ["0","0","2/3","2/3"], ["0","4/9","4/9","4/9"]


def fixed_shell(r):
    e=r+3
    n=[r,r+1,r+3]
    counts=[g*comb(16,k) for g,k in zip((2,3,1),n)]
    shell=sum(counts)
    stationary=[F(k,shell) for k in counts]
    one_up=F(1,4)*F(16-n[0],16)
    one_down=F(1,4)*F(2,3)*F(n[1],16)
    two_up=F(1,4)*F(1,3)*F(comb(16-n[1],2),120)
    two_down=F(1,4)*F(comb(n[2],2),120)
    transition=np.array([[1-one_up,one_up,0],[one_down,1-one_down-two_up,two_up],
                         [0,two_down,1-two_down]],dtype=object)
    for i,j in combinations(range(3),2):
        assert stationary[i]*transition[i,j]==stationary[j]*transition[j,i]
    assert all(sum(row)==1 for row in transition)
    def error(t):
        rows=np.linalg.matrix_power(transition,t)
        return max(sum(abs(v-q) for v,q in zip(row,stationary))/2 for row in rows)
    lo,hi=0,512
    assert error(hi)<F(1,10**4)
    while hi-lo>1:
        middle=(hi+lo)//2
        if error(middle)<=F(1,10**4):
            hi=middle
        else:
            lo=middle
    pair=stationary[0]/2 + stationary[1]/3
    double=stationary[0]/2
    across=F(16-r,16)*F(comb(15-r,2),120)*F(2,3)
    return {"e":e,"shell":shell,"weights_j012":counts,
            "transition_matrix_by_row":[[str(entry) for entry in row] for row in transition],
            "first_tick_worst_j_TV_at_most_1e_minus_4":hi,
            "worst_j_TV_one_step_before":round(float(error(hi-1)),12),
            "worst_j_TV_at_threshold":round(float(error(hi)),12),
            "particular_pair_singlet":str(pair),"two_old_pairs_both_singlet":str(double),
            "forced_two_contact_cross_old_pair_plus_3_all_started":str(across)}


def run():
    old=json.loads((HERE.parent/"2421/results.json").read_text(encoding="utf-8"))
    signed=old["trained_and_direct_receipts"]
    # Positive force's original 3 copies admit k=1 in the two addressed slots
    # in 2 deployment choices from 3 original units, or 4 choices from 2 units.
    rows={2:2*3*2*comb(14,2),1:4*3*2*comb(14,1),0:signed["-1"]["first_one"]}
    assert rows[2]+rows[1]==signed["1"]["first_one"] and rows=={0:420,1:336,2:1092}
    pure,mixed=physical()
    shells={str(r):fixed_shell(r) for r in range(3)}
    aggregated=sum(c*F(shells[str(r)]["forced_two_contact_cross_old_pair_plus_3_all_started"])
                   for r,c in rows.items())
    return {"true_first_receipts_by_remnant":rows,"shell_by_remnant":shells,
            "second_two_quanta_given_available_slots_original_contact_address_1_to_1234":pure,
            "second_two_quanta_given_available_slots_scrambled_initial_singlets":mixed,
            "cross_original_pair_forced_both_transfers_given_first_receipt":str(aggregated/sum(rows.values())),
            "same_pair_forced_both_transfers_given_first_receipt":"0",
            "cross_original_pair_forced_both_transfers_all_six":str(aggregated/old["denominator_all_six"])}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    blob=(json.dumps(run(),indent=2,ensure_ascii=False)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check or path.exists():
        assert path.read_bytes()==blob
    else:
        path.write_bytes(blob)
    print("2431 independent",sha256(blob).hexdigest()[:12])
