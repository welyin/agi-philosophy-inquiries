"""Exact integer branching constraints and a paid neutral clock on the original birth."""
import argparse
from fractions import Fraction
import hashlib
from itertools import combinations, permutations, product
import json
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent


def count_tables(n):
    possible=list(product(range(n),repeat=2))
    children=np.asarray(list(product(possible,repeat=n)))
    count=len(children)
    rows=np.arange(n)[None,:]
    batch=np.arange(count)[:,None]
    incidence=np.broadcast_to(np.eye(n,dtype=int),(count,n,n)).copy()
    incidence[batch,rows,children[:,:,0]]-=1
    incidence[batch,rows,children[:,:,1]]+=1
    reachable=np.broadcast_to(np.eye(n,dtype=bool),(count,n,n)).copy()
    reachable[batch,rows,children[:,:,0]]=True
    reachable[batch,rows,children[:,:,1]]=True
    for _ in range(n.bit_length()):
        reachable|=(reachable.astype(int) @ reachable.astype(int))>0
    selected=incidence[reachable.all(axis=(1,2))]
    if n==1:
        return {"strong":len(selected),"two_independent":0}
    # Every (n-1)-minor must vanish for two independent columns. All operations here are integral.
    size=n-1
    deficient=np.ones(len(selected),dtype=bool)
    for r in combinations(range(n),size):
        for c in combinations(range(n),size):
            det=np.zeros(len(selected),dtype=int)
            for p in permutations(range(size)):
                sign=(-1)**sum(p[i]>p[j] for i in range(size) for j in range(i+1,size))
                det+=sign*np.prod(selected[:,r,[c[j] for j in p]],axis=1)
            deficient &= det==0
    return {"strong":len(selected),"two_independent":int(sum(deficient))}


def calculate(config):
    counts={str(n):count_tables(n) for n in range(1,5)}
    assert all(counts[str(n)]["two_independent"]==0 for n in (1,2,3))
    assert counts["4"]["two_independent"]>0
    # Scalar phase on a role is a different task from a clock splitting within that role.
    scalar=np.array([1,-1,0]); splitting=np.array([1,1,0])
    for root,(le,ri) in enumerate(((0,2),(1,2),(0,1))):
        assert scalar[root]==scalar[le]+scalar[ri]
        assert splitting[root]==splitting[le]-splitting[ri]
    before=runpy.run_path(str(HERE/config["physical_birth"]))
    birth,_=before["original"]()
    y=before["Y"]
    identity=np.eye(2)
    roles=config["labels"]
    pairs=config["children"]
    q=config["charge"]
    h=config["clock"]
    rest=config["one_blank_rest_energy"]
    branches={}
    for i,(left,right) in enumerate(pairs):
        energy_in=2*rest*identity+h[i]*y
        energy_out=2*rest*np.eye(4)+h[left]*np.kron(y,identity)+h[right]*np.kron(identity,y)
        charge_in=q[i]*y
        charge_out=q[left]*np.kron(y,identity)+q[right]*np.kron(identity,y)
        projection=birth @ birth.conj().T
        swap=np.block([[np.zeros((2,2)),birth.conj().T],[birth,np.eye(4)-projection]])
        off=np.zeros((2,4))
        for a,b in [(energy_in,energy_out),(charge_in,charge_out)]:
            total=np.block([[a,off],[off.T,b]])
            np.testing.assert_allclose(swap @ total,total @ swap,atol=1e-13)
        np.testing.assert_allclose(swap @ swap,np.eye(6),atol=1e-13)
        branches[roles[i]]=roles[left]+roles[right]

    def rotation(angle):
        return np.cos(angle)*identity-1j*np.sin(angle)*y

    t=float(Fraction(config["dimensionless_clock_pulse_pi"]))*np.pi
    phi=float(Fraction(config["local_charge_pulse_pi"]))*np.pi
    neutral=np.array([1.,0.])
    reads={}
    for label,a,b in [("time",t,0.),("charge_on_right",0.,phi),
                      ("both",t,phi),("opposite_right_pulse",t,-phi)]:
        state=birth.conj().T @ np.kron(rotation(a),rotation(b)) @ birth @ neutral
        np.testing.assert_allclose(state,rotation(a-b) @ neutral,atol=1e-13)
        reads[label]=round(abs(np.vdot(neutral,state))**2,12)
    return {"labelled_ordered_tables":counts,"physical_birth_and_blank_swap":branches,
            "calibrated_clock_and_local_charge_return":reads,
            "normalized_three_role_residual_lower_bound":round(1/np.sqrt(15),12)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=json.dumps(calculate(json.loads((HERE/"inputs.json").read_bytes())),indent=2)+"\n"
    path=HERE/"results.json"
    if args.check:
        if path.read_text(encoding="utf-8")!=output:
            raise SystemExit("On-site clock and charge classification changed")
    else:
        path.write_text(output,encoding="utf-8")
    print("2003",hashlib.sha256(output.encode()).hexdigest()[:12])
