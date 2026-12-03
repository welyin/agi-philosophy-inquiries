"""Finite calorimeter history and an outgoing parity counter on the same contact."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def kernels(b, eta):
    # Rows are incoming occupations of the named heat bit, columns outgoing.
    prob = np.array([[1-eta*b,eta*b],[eta*(1-b),1-eta*(1-b)]])
    signed = np.array([[1-2*b+eta*b,-eta*b],[eta*(1-b),1-eta-2*b+eta*b]])
    assert np.max(np.abs(signed)-prob) < 1e-13
    return prob,signed


def schedule(b,p,L,eta,last):
    P,D = kernels(b,eta)
    pend,dend = kernels(b,last)
    joint = np.diag([1-p,p])@np.linalg.matrix_power(P,L-1)@pend
    recovered = np.array([1-p,p])@np.linalg.matrix_power(abs(D),L-1)@abs(dend)@np.ones(2)
    assert abs(joint.sum()-1) < 1e-11
    return {"early_swap_probability":eta,"last_swap_probability":last,
            "heat_distribution_minus_zero_plus": [joint[1,0],np.trace(joint),joint[0,1]],
            "mean_heat_in_gap_units":joint[0,1]-joint[1,0],"heat_history_best_bell":(1+recovered)/2}


def enumerate_visible(b,p,etas):
    # Sum over unobserved incoming energy eigenvalues and compare each measured history.
    L=len(etas)
    visibility=0.
    for path in itertools.product((0,1),repeat=L+1):
        total=0.
        for bits in itertools.product((0,1),repeat=L):
            w=p if path[0] else 1-p
            for j,(n,eta) in enumerate(zip(bits,etas)):
                prob=b if n else 1-b
                can_flip=(n!=path[j])
                flip=(path[j+1]!=path[j])
                trans=eta*can_flip if flip else 1-eta*can_flip
                w*=prob*trans
            total+=(-1)**sum(bits)*w
        via_kernel=(p if path[0] else 1-p)*math.prod(kernels(b,e)[1][path[i],path[i+1]]
                                                       for i,e in enumerate(etas))
        assert abs(total-via_kernel)<1e-14
        visibility+=abs(total)
    return visibility


def coherent_parity_certificate(b,etas):
    # No intermediate occupation measurements. Allow nontrivial collision
    # phases in all equal-energy blocks. Check the exact dilation amplitudes.
    L=len(etas)
    basis=list(itertools.product((0,1),repeat=L+1))
    index={s:i for i,s in enumerate(basis)}
    evolution=np.eye(len(basis),dtype=complex)
    for j,e in enumerate(etas):
        gate=np.eye(len(basis),dtype=complex)
        for i,s in enumerate(basis):
            if s[j]==s[-1]:
                gate[i,i]=np.exp(1j*(.31 if s[j] else -.14))
            elif s[j]==1:
                dest=list(s);dest[j],dest[-1]=dest[-1],dest[j]
                g=index[tuple(dest)]; c=math.sqrt(1-e); d=math.sqrt(e)*np.exp(.61j)
                gate[np.ix_([i,g],[i,g])]=[[c,-d.conjugate()],[d,c]]
        np.testing.assert_allclose(gate.conj().T@gate,np.eye(len(basis)),atol=1e-14)
        evolution=gate@evolution
    maximum=0.
    for t0 in (0,1):
        plus=np.array([math.sqrt(b**sum(s[:-1])*(1-b)**(L-sum(s[:-1]))) if s[-1]==t0 else 0.
                       for s in basis])
        minus=plus*np.array([(-1)**sum(s[:-1]) for s in basis])
        correction=np.array([(-1.)**(sum(s[:-1])+s[-1]-t0) for s in basis])
        residual=np.linalg.norm(evolution@minus-correction*(evolution@plus))
        maximum=max(maximum,residual)
    assert maximum < 1e-13
    return maximum


def calculate():
    original=json.loads((HERE.parent/"2475/results.json").read_bytes())
    arrays=[original[k] for k in original if k.startswith(("p0_ten","p1_ten"))]
    assert len(arrays)==2
    u,v=[np.sqrt(np.array(x)/sum(x)) for x in arrays]
    b=np.linalg.norm(u-v)**2/4
    L=original["slots"]
    p=.25
    schedules=[schedule(b,p,L,e,1.) for e in (0.,.5,.9,1.)]
    ideal=np.array([p*(1-b),(1-p)*(1-b)+p*b,(1-p)*b])
    for row in schedules:
        np.testing.assert_allclose(row["heat_distribution_minus_zero_plus"],ideal,atol=1e-11)
    assert schedules[1]["heat_history_best_bell"]<.995
    assert abs(schedules[-1]["heat_history_best_bell"]-1)<1e-12
    etas=[.19,.71,.38]
    test=enumerate_visible(.18,.25,etas)
    acc=np.array([.75,.25])
    for e in etas:
        acc=acc@abs(kernels(.18,e)[1])
    assert abs(acc.sum()-test)<1e-14
    residual=coherent_parity_certificate(.18,etas)
    return {"round":2476,"number_opportunities":L,"per_slot_difference_probability":b,
            "initial_excitation_probability":p,"schedules_comparable_at_exact_net_heat":schedules,
            "heat_plus_outgoing_parity_bell":1.,"full_history_eigenvalue_enumeration_witness":test,
            "coherent_three_collisions_max_intertwining_error":residual}


def tidy(x):
    if isinstance(x,dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list):
        return [tidy(v) for v in x]
    return round(float(x),10) if isinstance(x,(float,np.floating)) else x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=json.dumps(tidy(calculate()),indent=2)+"\n"
    dest=HERE/"independent_results.json"
    if args.check:
        if dest.read_text(encoding="utf8")!=payload:
            raise SystemExit("2476 independent result differs")
    else:
        dest.write_text(payload,encoding="utf8")
    print("2476 independent OK",hashlib.sha256(payload.encode()).hexdigest()[:12])
