"""Return of the twelve same-energy, two-address inventory words with an old partner."""
import argparse
import hashlib
import json
import math
from collections import Counter
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
WORDS=list(permutations(range(4),2))  # berths of A and B, both high; stop word 00


def bits(word):
    return tuple(int(j in word) for j in range(4))


def relation(word):
    x=bits(word)
    return next(j-1 for j in range(1,4) if x[j]==x[0])


def refund_energy(word, parent_sign):
    """After birth, each store carries exactly the excitation its packet paid."""
    paid=bits(word)
    hands=tuple(parent_sign^x for x in paid)
    empty=(0,)*len(paid)
    gap=F(5,2)
    packet_base=len(paid)*F(3,4)
    def energy(packet,stores):
        return packet_base+gap*(sum(packet)+sum(stores))
    initial=energy(paid,empty)
    assert energy(empty,paid)==initial==8
    # The registered resonant swap acts on the packet and store only.
    after_swap=tuple((store,packet,hand) for packet,store,hand in zip(empty,paid,hands))
    packets,stores,unchanged_hands=zip(*after_swap)
    assert packets==paid and stores==empty and unchanged_hands==hands
    receipts=tuple(zip(paid,packets))
    assert all(paid_in==paid_back for paid_in,paid_back in receipts)
    return energy(packets,stores)-initial,energy(paid,paid)-initial


def bell_fidelity_for_records(records):
    counts=Counter(records)
    return sum(F(n,len(records))**2 for n in counts.values())


def sharp_bound(m,g):
    return (math.sqrt(g)+math.sqrt((m-1)*(1-g)))**2/m


def symmetric_receipt(group,g):
    classes=sorted(set(group))
    m=len(classes)
    d=len(group)
    ops=[np.diag([math.sqrt(g if c==k else (1-g)/(m-1)) for c in group])
         for k in classes]
    assert np.allclose(sum(a.conj().T@a for a in ops),np.eye(d))
    true_g=sum(abs(a[i,i])**2 for k,a in zip(classes,ops)
               for i,c in enumerate(group) if c==k)/d
    f=sum(abs(np.trace(a))**2 for a in ops)/d**2
    assert abs(true_g-g)<1e-13 and abs(f-sharp_bound(m,g))<1e-13
    return round(float(f),11)


def instrument_check(group):
    """Numerical check on unrecovered and outcome-corrected random instruments."""
    rng=np.random.default_rng(2105)
    d=len(group)
    m=len(set(group))
    v=rng.normal(size=(2*m*d,d))+1j*rng.normal(size=(2*m*d,d))
    isometry=np.linalg.qr(v)[0].reshape((m,2,d,d))
    columns=np.arange(d)
    true_p=np.sum(abs(isometry)**2,axis=(1,2))
    assert np.allclose(true_p.sum(axis=0),1)
    g=np.mean(true_p[np.asarray(group),columns])
    for correct in (False,True):
        ops=isometry.copy()
        if correct:
            for k in range(m):
                u,s,vh=np.linalg.svd(ops[k,0])
                ops[k]=vh.conj().T@u.conj().T@ops[k]
        f=np.sum(abs(np.trace(ops,axis1=2,axis2=3))**2)/d**2
        assert f<=sharp_bound(m,g)+1e-12


def run():
    old=json.loads((HERE.parent/"2096"/"results.json").read_bytes())
    q2=F(old["fixed_kinetic_offsets"]["kinetic_high_count_0_1_2_from_two_meters"][2])
    assert q2==F(12,21)
    group=[relation(w) for w in WORDS]
    assert Counter(group)=={0:4,1:4,2:4}
    refunds={refund_energy(w,s) for w in WORDS for s in (0,1)}
    assert refunds=={(0,5)}
    from_stores,from_supply=refunds.pop()
    for s in (0,1):
        hands=[tuple(x^s for x in bits(w)) for w in WORDS]
        for w,hand in zip(WORDS,hands):
            assert sum(F(3,4)+F(5,2)*x for x in bits(w))==8
            assert 4*F(3,4)+sum(F(5,2)*(x!=s) for x in hand)==8
            assert relation(w)==next(j-1 for j in range(1,4) if hand[j]==hand[0])
        assert bell_fidelity_for_records(hands)==F(1,6)
        assert bell_fidelity_for_records(list(zip(hands,[w[0] for w in WORDS])))==F(1,12)
    assert bell_fidelity_for_records(group)==F(1,3)
    instrument_check(group)
    within=[w for w in WORDS if set(w)=={0,1}]
    assert len(within)==2
    dual=[bell_fidelity_for_records([bits(w) for w in within]),
          bell_fidelity_for_records([w[0] for w in within])]
    assert dual==[1,F(1,2)]
    trials={}
    for guess in [F(1,3),F(2,3),F(9,10),F(99,100),F(1)]:
        trials[str(guess)]=symmetric_receipt(group,float(guess))
    return dict(legal_high_two_words=len(WORDS),classical_ready_high_two=str(q2),
                energy_of_original_four_packet_inventory_J=8,
                high_two_births_keep_children_and_filled_stores_external_refund_J=int(from_supply),
                high_two_births_keep_hands_and_receipts_refund_from_stores_external_J=int(from_stores),
                group_ranks_for_three_relations=[4,4,4],group_ranks_for_six_high_pairs=[2]*6,
                max_partner_return_by_relation_guess_probability=trials,
                exact_three_relation_six_pair_full_word=["1/3","1/6","1/12"],
                fixed_pair_AB_qubit_joint_return_with_and_without_exposed_A_address=[
                    str(dual[1]),str(dual[0])])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    data=(json.dumps(run(),indent=2)+"\n").encode()
    if parser.parse_args().check:
        if data!=path.read_bytes():
            raise SystemExit("partner return or address receipt test changed")
    else:
        path.write_bytes(data)
    print("2105 independent same-energy return",hashlib.sha256(data).hexdigest()[:12])

