"""Folded records of three orientation pairs, invariant challenge and partner return."""
from pathlib import Path
import argparse
import hashlib
import json
import math

import numpy as np


HERE=Path(__file__).resolve().parent
I=np.eye(2)
X=np.array([[0.,1.],[1.,0.]])
Z=np.diag([1.,-1.])


def tensor(*factors):
    a=np.ones((1,1))
    for b in factors:
        a=np.kron(a,b)
    return a


def probe(theta,n):
    v=np.array([math.cos(theta),-1j*math.sin(theta)])
    out=np.array([1.])
    for _ in range(n):
        out=np.kron(out,v)
    return out


def density(x):
    return np.outer(x,x.conj())


def calculations():
    n=3
    size=2**n
    J=tensor(*[X]*n)
    whole=np.eye(size)
    weight=np.array([i.bit_count() for i in range(size)])
    folded=np.minimum(weight,n-weight)
    measurement={(m,j):np.diag(folded==m)@(whole+j*J)/2
                 for m in range(n//2+1) for j in (-1,1)}
    assert np.allclose(sum(measurement.values()),whole)
    a,b=math.pi/6,math.pi/3
    theta0=a
    undo=tensor(*[math.cos(theta0)*I+1j*math.sin(theta0)*X]*n)
    phase_resource=tensor(Z,*[I]*(n-1))
    assert np.allclose(J@phase_resource,-phase_resource@J)
    # An equal-old-partner witness detects coherence for every accepted branch.
    bell=np.array([1.,0,0,1])/math.sqrt(2)
    outputs={}
    states=[]
    for label,theta in [("w_one_quarter",a),("w_three_quarters",b)]:
        v=probe(theta,n)
        state=(density(v)+density(J@v))/2
        states.append(state)
        measures={}
        for mode,model in [("original",v),("inverse_pi_over_6",undo@v)]:
            bins={}
            fsum=0
            for (m,j),p in measurement.items():
                plus,minus=p@model,p@J@model
                pr=float(np.vdot(plus,plus).real)
                assert np.allclose(minus,j*plus)
                if j==-1:
                    plus=phase_resource@plus
                    minus=-phase_resource@minus
                joint=(np.kron([1,0,0,0],plus)+np.kron([0,0,0,1],minus))/math.sqrt(2)
                reduced=joint.reshape(4,size)@joint.reshape(4,size).conj().T
                assert np.allclose(reduced,pr*density(bell))
                fidelity=bell@reduced@bell
                assert abs(fidelity.imag)<1e-12
                fsum+=float(fidelity.real)
                bins[f"m{m}_j{j:+}"]=pr
            assert abs(fsum-1)<1e-12
            measures[mode]={"branches":bins,"all_trial_partner_fidelity":fsum,
                            "m_positive":sum(v for k,v in bins.items() if k.startswith("m1"))}
        outputs[label]=measures
    dg=states[1]-states[0]
    assert np.allclose(J@dg,dg@J)
    D=np.abs(np.linalg.eigvalsh(dg)).sum()/2
    delta=b-a
    overlaps=[abs(math.cos(delta)**n+j*(-1j*math.sin(delta))**n) for j in (-1,1)]
    analytical=sum(math.sqrt(1-v*v) for v in overlaps)/2
    assert abs(analytical-D)<1e-12 and abs(D-.75)<1e-12
    before=[setd["original"]["branches"] for setd in outputs.values()]
    assert all(abs(before[0][key]-before[1][key])<1e-12 for key in before[0])
    assert abs(outputs["w_three_quarters"]["inverse_pi_over_6"]["m_positive"]-9/16)<1e-12
    return {"number_of_pairs":n,"cases":outputs,"twirled_trace_distance":float(D),
            "optimal_equal_prior_success":(1+float(D))/2,
            "inverse_pulse_decision_success":(1+9/16)/2,
            "parity_negative_probability_all_trials":.5,
            "positive_only_exchange_exposure_radians":math.pi-theta0}


def rounded(v):
    if isinstance(v,dict): return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,float): return round(v,10) or 0.
    return v


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    data=(json.dumps(rounded(calculations()),sort_keys=True,indent=2)+"\n").encode()
    p=HERE/"independent_results.json"
    if args.check:
        assert p.read_bytes()==data
    else:
        p.write_bytes(data)
    print("2490 independent "+hashlib.sha256(data).hexdigest()[:12])
