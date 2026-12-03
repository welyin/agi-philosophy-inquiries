"""Signed original heat, two fully run six-store copies, and an unlabelled gravitational record."""
import argparse
import hashlib
import itertools
import json
import math
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
IWORD, FWORD = (0,2), (1,1)


def old_source(word):
    a,b=word
    u,v=F(1,4),F(1,2)
    return u**a*v**b/((1+u+u**2)*(1+v+v**2))


def routed_sites(word):
    a,b=word
    left=(0,2,1) if a==1 else (a,0,2)
    return tuple(i+j for i,j in zip(left,(b,2,0)))


def flip(word, flip_bit):
    if flip_bit and word in (IWORD,FWORD):
        return FWORD if word==IWORD else IWORD
    return word


def add(x,y):
    return tuple(a+b for a,b in zip(x,y))


def best_error(table):
    return sum(sum(hist.values())-max(hist.values()) for hist in table.values())


def history_oracles():
    hist=defaultdict(lambda:defaultdict(F))
    glabel=defaultdict(lambda:defaultdict(F))
    endpoint=defaultdict(lambda:defaultdict(F))
    known_magnitude=defaultdict(lambda:defaultdict(F))
    outcomes=defaultdict(F)
    for word in itertools.product(range(3),repeat=2):
        p=old_source(word)
        active=word in (IWORD,FWORD)
        other=flip(word,True) if active else word
        bits=itertools.product(range(2),repeat=2) if active else [(0,0)]
        for first,second in bits:
            u,v=flip(word,first),flip(other,second)
            q=u[0]-word[0]
            mass=p/4 if active else p
            anonymous=tuple(sorted(((word,u),(other,v))))
            ends=(add(routed_sites(word),routed_sites(other)),
                  add(routed_sites(u),routed_sites(v)))
            outcomes[q]+=mass
            hist[anonymous][q]+=mass
            glabel[((word,u),(other,v))][q]+=mass
            endpoint[ends][q]+=mass
            known_magnitude[(anonymous,abs(q))][q]+=mass
    assert [outcomes[i] for i in (1,-1,0)]==[F(8,147),F(4,147),F(135,147)]
    assert best_error(hist)==F(6,147) and best_error(known_magnitude)==F(2,147)
    assert best_error(glabel)==0
    assert best_error(endpoint)>=best_error(hist)
    return {"plus_minus_zero_all_launches":[str(outcomes[i]) for i in (1,-1,0)],
            "unrouted_sign_error_all_launches_lower":str(F(4,147)),
            "fully_routed_anonymous_histories_error":str(best_error(hist)),
            "fully_routed_with_original_absolute_heat_given_error":str(best_error(known_magnitude)),
            "pooled_station_endpoints_only_error":str(best_error(endpoint)),
            "specimen_labels_accessible_error":str(best_error(glabel)),
            "pooled_routed_active_start":list(add(routed_sites(IWORD),routed_sites(FWORD))),
            "joint_all_launch_lower_bound_if_each_mirror_TV_at_most_one_tenth":str(F(6,147)*F(9,10))}


def independent_supplies():
    # Both complete six-store preparations now satisfy the original independence tests.
    one=[]
    for word in itertools.product(range(3),repeat=2):
        if word in (IWORD,FWORD):
            one.extend([((word,word),old_source(word)/2),
                        ((word,flip(word,True)),old_source(word)/2)])
        else:
            one.append(((word,word),old_source(word)))
    anonymous=defaultdict(lambda:defaultdict(F))
    total=defaultdict(F)
    unsigned=defaultdict(lambda:defaultdict(F))
    for (ha,pa),(hb,pb) in itertools.product(one,repeat=2):
        a=ha[1][0]-ha[0][0]
        b=hb[1][0]-hb[0][0]
        both=tuple(sorted((ha,hb)))
        anonymous[both][a]+=pa*pb
        unsigned[(both,abs(a))][a]+=pa*pb
        total[a+b]+=pa*pb
    assert best_error(anonymous)==F(1652,21609)
    assert best_error(unsigned)==F(32,21609)
    assert sum(total.values())==1
    assert total[2]==F(64,21609) and total[-2]==F(16,21609)
    assert sum(q*p for q,p in total.items())==F(8,147)
    return {"independent_copies_anonymous_error":str(best_error(anonymous)),
            "independent_copies_with_original_magnitude_error":str(best_error(unsigned)),
            "independent_copies_all_launch_total_heat_minus2_to_plus2":[str(total[q]) for q in range(-2,3)]}


def quantum_readers():
    X=np.array([[0,1],[1,0]],complex)
    Z=np.diag([1.,-1.])
    eye=np.eye(2)
    S=np.eye(4)[[0,2,1,3]]
    # Complete interactions and pointer readouts may fail to commute in time.
    observables=[(np.kron(X,eye)+np.kron(eye,X))/2,
                 (np.kron(Z,eye)+np.kron(eye,Z))/2,
                 np.kron(X,X)]
    assert all(np.allclose(S @ o @ S,o) for o in observables)
    assert np.linalg.norm(observables[0] @ observables[1]-observables[1] @ observables[0])>.9
    exchange=np.kron((eye-1j*X)/math.sqrt(2),(eye-1j*X)/math.sqrt(2))
    spectral=[np.linalg.eigh(o) for o in observables]
    def sequence(bitstring):
        A=exchange
        for bit,(val,vec) in zip(bitstring,spectral):
            M=(vec*np.sqrt((1+(-1)**bit*.67*val)/2))@vec.conj().T
            A=M @ A
        return A
    err=0.
    weight=0.
    for bits in itertools.product(range(2),repeat=3):
        op=sequence(bits)
        # From named i,f vs f,i, compare port record with exchanged final pair.
        pr=np.abs(op[:,1])**2
        other=np.abs(op[:,2])**2
        err=max(err,float(np.max(np.abs(S@pr-other))))
        weight+=sum(pr)
    assert err<1.e-13 and abs(weight-1)<1.e-13
    return {"quantum_pointer_sequences":8,"max_probability_defect_below_1e_13":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result={"round":2574,"empirical_data":False,**history_oracles(),**independent_supplies(),**quantum_readers()}
    target=HERE/"independent_results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8"))==result
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("PASS 2574 independent",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
