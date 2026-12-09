"""A local pair reservoir and real-space charged packets in a finite half-filled bridge solid."""
import argparse
import json
import math
from itertools import product
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
SHAPE=(3,2,2)
M=np.array(P["internal_dimer_exchanges"])
L=np.array(P["zero_energy_link_amplitudes"])
R=P["end_arm_ratio_A_over_B"]
MU=P["mu_relative_to_symmetric_center"]
X=np.array([[0,1],[1,0]])
Y=np.array([[0,-1j],[1j,0]])
Z=np.diag([1.,-1.])
S=1j*Y
LINKS=[np.eye(2),1j*X,1j*Y,1j*Z]


def ix(cell,port):
    site=np.ravel_multi_index(tuple(np.array(cell)%SHAPE),SHAPE)*10+port
    return slice(2*site,2*site+2)


def compute_case(bias):
    size=int(np.prod(SHAPE))*20
    h=np.zeros((size,size),complex)
    phase=np.tile([1,-1,-1,1,-1,1,-1,1,-1,1],np.prod(SHAPE))
    partner=np.kron(np.diag(phase),S)
    for loc in product(*(range(i) for i in SHAPE)):
        b=ix(loc,1)
        for j in range(4):
            offset=np.zeros(3,int)
            if j: offset[j-1]=1
            a=ix(np.array(loc)-offset,0)
            u,v=ix(loc,2+2*j),ix(loc,3+2*j)
            h[u,a]=math.sqrt(R*L[j]*M[j])*np.eye(2)
            h[v,u]=M[j]*np.eye(2)
            h[b,v]=math.sqrt(L[j]*M[j]/R)*LINKS[j]
        h[ix(loc,6),ix(loc,6)]=bias*np.eye(2)/2
    h+=h.conj().T
    en,vec=np.linalg.eigh(h)
    lo=en<MU
    assert np.sum(lo)*2==size and min(abs(en-MU))>.1
    occ=vec[:,lo]@vec[:,lo].conj().T
    source=ix((0,0,0),6)
    recv=ix((0,-1,0),0)
    n=float(occ[source.start,source.start].real)
    np.testing.assert_allclose(occ[source,source],n*np.eye(2),atol=3e-14)
    # The real-space hole basis is c_j|filled>; it evolves with -h^T.
    e0=(np.eye(size)-occ)[:,source.start]/math.sqrt(1-n)
    h0=occ.conj()[:,source.start+1]/math.sqrt(n)
    rows=[]
    for t in [0.,.35,1.2,2.4]:
        electron=vec@(np.exp(-1j*(en-MU)*t)*(vec.conj().T@e0))
        hole=vec.conj()@(np.exp(1j*(en-MU)*t)*(vec.T@h0))
        pe=(abs(electron)**2).reshape(-1,2).sum(axis=1)
        ph=(abs(hole)**2).reshape(-1,2).sum(axis=1)
        held=np.vdot(electron,partner@hole)
        # Gamma of the chosen source is -1 and S|down>=|up>.
        if not bias:
            np.testing.assert_allclose(held,-np.exp(-2j*MU*t),atol=2e-13)
            assert max(abs(pe-ph))<4e-14
        rows.append({"time":t,"A_previous_y_electron":pe[recv.start//2],
                     "A_previous_y_hole":ph[recv.start//2],
                     "packet_total_variation":sum(abs(pe-ph))/2,
                     "coherent_partner_overlap_squared":abs(held)**2,
                     "partner_relative_amplitude":[held.real,held.imag]})
    return {"u_y_offset":bias,"local_n_each_spin":n,"local_injection_strengths_e_h":[1-n,n],
            "single_local_reservoir_pair_delivered":1-n,"clean_addition_after_single_local_pi":n*(1-n),
            "extra_neutral_excitations_and_pair_delivered":(1-n)**2,
            "conditional_clean_fraction_if_bank_delivered":n,
            "packet_rows":rows}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else: assert math.isclose(a,b,rel_tol=1e-8,abs_tol=2e-12),(a,b)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    results=[compute_case(b) for b in [0.,.8]]
    dest=HERE/"independent_results.json"
    if args.check:
        compare(results,json.loads(dest.read_text(encoding="utf8")))
        print("3379 charged real-space packets and the local pair-bank test verified")
    else:
        dest.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")
