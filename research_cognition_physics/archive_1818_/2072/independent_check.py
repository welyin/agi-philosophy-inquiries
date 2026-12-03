"""Zero initial rotor momentum: two addresses, rotor calorimetry and the surviving code."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
import hashlib
import json
from math import pi,sqrt
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
K=(-1,0,1)
TAU=3*pi/2


def collision(i,n,r):
    # From an address eigenstate only five triples can be reached: (i,b,b) or (a,a,i).
    states=sorted({(i,b,b) for b in K}|{(a,a,i) for a in K})
    left=np.array([float(a==b and c==i) for a,b,c in states])/sqrt(3)
    right=np.array([float(a==i and b==c) for a,b,c in states])/sqrt(3)
    assert len(states)==5 and abs(left@right-1/3)<1e-12
    momenta=[n+a-i for a,b,c in states]
    bonds=np.outer(left,left)+np.outer(right,right)
    h=r*np.diag(np.square(momenta))-bonds
    spectrum,basis=np.linalg.eigh(h)
    end=basis@(np.exp(-1j*TAU*spectrum)*(basis.T@right))
    np.testing.assert_allclose(end.conj()@h@end,right@h@right,atol=1e-12)
    dist=defaultdict(float)
    for m,amplitude in zip(momenta,end):
        dist[m]+=float(abs(amplitude)**2)
    assert abs(sum(dist.values())-1)<1e-12
    return dist


def calorimeter(i,k,r):
    first=collision(i,0,r)
    second=defaultdict(float)
    for n,pr in first.items():
        for m,cond in collision(k,n,r).items():
            second[m*m]+=pr*cond
    return {"first_energy_in_E":round(sum(p*n*n for n,p in first.items()),10),
            "final_energy_in_E":round(sum(p*e for e,p in second.items()),10),
            "n_squared_0_1_4_9_16":[round(second[x],10) for x in (0,1,4,9,16)],
            "threshold_4":round(sum(p for e,p in second.items() if e>=4),10)}


def two_copy_code(alpha):
    labels=list(product(K,repeat=2))
    q=np.array([i+k for i,k in labels])
    from_rotor=np.zeros((9,9),complex)
    from_classical=np.zeros_like(from_rotor)
    for j in K:
        phase=np.array([np.exp(-1j*alpha*(j-i)**2) for i,k in labels])
        resolved=np.zeros_like(from_rotor)
        for j2 in K:
            for n in range(-4,5):
                amplitudes=phase*(n==j+j2-q)/3
                resolved+=np.outer(amplitudes,amplitudes.conj())
        imitation=np.zeros_like(from_rotor)
        for t in range(5):
            vec=phase*np.exp(2j*pi*t*q/5)
            imitation+=np.outer(vec,vec.conj())/15
        np.testing.assert_allclose(resolved,imitation,atol=1e-13)
        from_rotor+=resolved
        from_classical+=imitation
    np.testing.assert_allclose(from_rotor,from_classical,atol=1e-13)
    ids=np.where(q==0)[0]
    fix=np.array([np.exp(1j*alpha*i*i) for i in K])
    gram=from_rotor[np.ix_(ids,ids)]*np.outer(fix,fix.conj())
    np.testing.assert_allclose(gram.imag,0,atol=1e-13)
    assert min(gram.real.ravel()) > -1e-12
    return {"corrected_code_multiplier":np.round(gram.real,10).tolist(),
            "optimal_entanglement_fidelity":round(float(gram.real.sum()/9),10)}


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    assert cfg["address_indices"]==list(K)
    r=cfg["rotor_energy_over_gap"]
    rows={}
    for name,ratio in (("impulsive",0),("mobile_during_both_contacts",r)):
        same=calorimeter(1,1,ratio)
        opposite=calorimeter(-1,1,ratio)
        np.testing.assert_allclose(same["first_energy_in_E"],opposite["first_energy_in_E"])
        rows[name]={"equal_signs":same,"opposite_signs":opposite,
                    "threshold_contrast":round(same["threshold_4"]-opposite["threshold_4"],10)}
    assert abs(rows["impulsive"]["threshold_contrast"]-4/9)<1e-9
    return {"initial_relative_momentum":0,"rotor_calorimetry":rows,
            "two_input_port_channels":{"no_wait":two_copy_code(0),
                "main_wait":two_copy_code(pi/6),"longer_wait":two_copy_code(pi/3)},
            "pulse_error_bound_one_history":round(20*TAU*r,10),
            "pulse_error_bound_two_history_contrast":round(40*TAU*r,10),
            "ideal_high_tail_unambiguous_equal_signs_rate":str(F(1,3))}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(calculate(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=data:
            raise SystemExit("stored results differ")
    else:
        path.write_bytes(data)
    print("2072 rotor calorimetry",hashlib.sha256(data).hexdigest()[:12])
