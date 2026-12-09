"""Independent coordinate-sector evolution for two arriving tagged cargo packets."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T_COLLIDE = 2.3
P = 16 * 2 * math.pi / 400
Q = 64 * 2 * math.pi / 400
STATES = list(itertools.product(range(3),repeat=2))
DIAG = np.array([(P-Q*(s.count(0)-s.count(1)))**2/200
                 + .12*s.count(1) + .7*s.count(2) for s in STATES])


def evolution(h,t):
    eig, v = np.linalg.eigh(h)
    return (v * np.exp(-1j*t*eig)) @ v.T.conj()


def hop(t):
    # Spin 2 as symmetric power of four independent spin 1/2 flips.
    u = np.array([[math.cos(t/2),-1j*math.sin(t/2)],
                  [-1j*math.sin(t/2),math.cos(t/2)]])
    tr = np.kron(np.kron(u,u),np.kron(u,u))
    inj = np.zeros((16,5))
    for row in range(16):
        n = row.bit_count()
        inj[row,n] = 1 / math.sqrt(math.comb(4,n))
    return inj.T@tr@inj


def onsite(r,a,b):
    h = np.diag(DIAG.copy())
    couplings = [.65/math.sqrt(3),.55/math.sqrt(3)]
    for j,s in enumerate(STATES):
        for who, permitted in enumerate((a,b)):
            state = s[who]
            if not permitted or state == 2:
                continue
            target = list(s)
            target[who] = 2
            i = STATES.index(tuple(target))
            entry = couplings[state]*math.sqrt(2+s.count(state))*(r if 2 in s else 1)
            h[i,j] = h[j,i] = entry
    return evolution(h,T_COLLIDE)[:,0]


def single_state(i):
    v = np.zeros(5,complex)
    v[i] = 1
    return v


def simulate(r,ta,tb,init_a,init_b,sa,sb):
    incoming = np.outer(hop(ta)@init_a,hop(tb)@init_b)
    after = np.zeros((9,5,5),complex)
    by_access = {(a,b):onsite(r,a,b) for a,b in itertools.product((False,True),repeat=2)}
    for i,j in itertools.product(range(5),repeat=2):
        after[:,i,j] = incoming[i,j]*by_access[i==2,j==2]
    result = np.empty_like(after)
    for k,s in enumerate(STATES):
        # Internal bare phases commute with each flight. They are spatially constant in each final sector.
        va = np.eye(5) if s[0]==2 else hop(sa)
        vb = np.eye(5) if s[1]==2 else hop(sb)
        result[k] = va@after[k]@vb.T
    dist = abs(result)**2
    assert abs(dist.sum()-1)<1e-12
    ng2 = STATES.index((1,1))
    middle = abs(incoming[2,2])**2
    independent_charge = float(middle*abs(by_access[True,True][ng2])**2)
    assert abs(dist[ng2].sum()-independent_charge)<1e-13
    # Both cargos end in g1 and return to original endpoints, which are dark under free mirror passage.
    delta = by_access[True,True][0]-by_access[True,False][0]-by_access[False,True][0]+by_access[False,False][0]
    return {"arrival_both":float(middle),"n_minus_4":float(dist[ng2].sum()),
            "g1_double_dark_return":float(dist[0,0,4]),
            "g1_double_dark_connected_part":float(middle*abs(hop(sa)[0,2]*hop(sb)[4,2]*delta)**2),
            "both_g2_ordered_mirror_ends":float(dist[ng2,4,0]),
            "both_g2_either_opposite_ends":float(dist[ng2,4,0]+dist[ng2,0,4]),
            "both_g1_ordered_mirror_ends":float(dist[0,4,0]),
            "joint_mirror_ends_any_internal":float(dist[:,4,0].sum()),
            "support_mean_impulse":float(sum(dist[k].sum()*Q*(2-s.count(0)+s.count(1))
                                            for k,s in enumerate(STATES)))}


def calculate():
    left, right, near = single_state(0),single_state(4),single_state(3)
    result = {}
    for name,r in (("hard",0),("split",1),("harmonic",math.sqrt(2))):
        records = {}
        for label,t,a,b in (
            ("opposite_ends",math.pi/2,left,right),
            ("published_plus",math.pi/3,left,(right+1j*near)/math.sqrt(2)),
            ("published_minus",math.pi/3,left,(right-1j*near)/math.sqrt(2)),
            ("even_disjoint",math.pi/3,(left+right)/math.sqrt(2),near),
            ("odd_disjoint",math.pi/3,(left-right)/math.sqrt(2),near)):
            records[label] = simulate(r,t,t,a,b,math.pi-t,math.pi-t)
        assert abs(records['even_disjoint']['arrival_both']-243/2048)<1e-14
        assert records['odd_disjoint']['n_minus_4']<1e-27
        assert abs(records['opposite_ends']['arrival_both']-9/64)<1e-14
        result[name] = records
    return result


def check(found,stored):
    if isinstance(found,dict):
        assert found.keys()==stored.keys()
        for k in found:
            check(found[k],stored[k])
    else:
        assert math.isclose(found,stored,abs_tol=1e-13,rel_tol=1e-11)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--check",action="store_true")
    opt=ap.parse_args(); file=HERE/"independent_results.json"
    data=calculate()
    if opt.write:
        file.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    if opt.check:
        check(data,json.loads(file.read_text(encoding="utf-8-sig")))
        print("2939: independent coordinate-resolved two-cargo check OK")
