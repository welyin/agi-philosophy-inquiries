"""Test one and the same feedback reservoir against the actual singlet boundary."""

import argparse
import hashlib
import itertools
import json
import math
import runpy
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
INPUTS = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=3e-12)


def embed_pairs(old):
    v4, v6 = [old["singlet_basis"](j) for j in (4, 6)]
    singlet = np.array([0, 1, -1, 0]) / np.sqrt(2)
    base = np.kron(v4, singlet[:, None]).reshape((2,)*6+(2,))
    isometries = {}
    for pair in itertools.combinations(range(6), 2):
        order = [i for i in range(6) if i not in pair] + list(pair)
        axes = list(np.argsort(order)) + [6]
        w = v6.conj().T @ base.transpose(axes).reshape((64,2))
        close(w.conj().T @ w, np.eye(2))
        isometries[pair] = w
    return isometries


def contact(w, angle):
    """Ordered Hilbert space (four, six) times the same thermal qubit."""
    transition = np.zeros((7, 7), complex)
    transition[2:, :2] = w
    down = np.array([[0, 1], [0, 0]])
    forward = np.kron(transition, down)
    swap = forward + forward.conj().T
    u = np.eye(14) - 1j*math.sin(angle)*swap + (math.cos(angle)-1)*(swap@swap)
    epsilon = np.repeat([4., 6.], [2, 5])
    energy = np.diag(np.repeat(epsilon,2) + np.tile([0.,2.],7))
    close(u.conj().T @ u, np.eye(14))
    close(energy @ u, u @ energy)
    return u


def effective(channel, thermal, rho):
    joint = np.kron(rho, np.diag([1-thermal,thermal]))
    final = sum(u@joint@u.conj().T for u in channel)/len(channel)
    return np.trace(final.reshape((7,2,7,2)),axis1=1,axis2=3), np.trace(
        final.reshape((7,2,7,2)),axis1=0,axis2=2)


def run():
    old=runpy.run_path(str(HERE/INPUTS["previous_boundary_code"]))
    heat=runpy.run_path(str(HERE/INPUTS["previous_thermal_code"]))
    flow=runpy.run_path(str(HERE/INPUTS["previous_flow_code"]))
    w=embed_pairs(old)
    pairs=list(w)
    projections=[v@v.conj().T for v in w.values()]
    gram=np.array([[np.trace(p@q).real for q in projections] for p in projections])
    analytic=np.array([[2 if i==j else (.5 if set(i)&set(j) else 1)
                        for j in pairs] for i in pairs])
    close(gram,analytic)
    centered=gram-4/5
    close(np.linalg.eigvalsh(centered),[0]*6+[2]*9)
    star=[v for pair,v in w.items() if INPUTS["star_center_zero_based"] in pair]
    close(sum(v@v.conj().T for v in star)/5, 2*np.eye(5)/5)
    # For coherent retained labels the full post-selected reverse process is
    # proportional to an isometry even on a five-level input entangled with a partner.
    reverse=np.vstack([v.conj().T for v in star])/np.sqrt(5)
    close(reverse.conj().T@reverse,2*np.eye(5)/5)
    src=Fraction(1,4)
    pstar=Fraction(2,7)
    ref=np.diag([.25]*2+[.1]*5)
    full=[contact(v,math.pi/2) for v in star]
    partial=[contact(v,math.pi/4) for v in star]
    # KMS self-adjointness in the Heisenberg picture, on all 49 matrix units.
    weights=np.sqrt(np.outer(np.diag(ref),np.diag(ref))).reshape(-1)
    for family in (full,partial):
        smap=np.vstack([effective(family,float(pstar),unit.reshape(7,7))[0].reshape(-1)
                        for unit in np.eye(49)]).T
        adjoint=smap.conj().T
        close(weights[:,None]*adjoint,adjoint.conj().T*weights[None,:])
        for u in family:
            gibbs=np.kron(ref,np.diag([1-float(pstar),float(pstar)]))
            close(u@gibbs@u.conj().T,gibbs)
    cases=[]
    for p,x in ((src,Fraction(0)),(src,Fraction(1,7)),(pstar,Fraction(1,2))):
        branch=[]
        for r in (0,1):
            physical,ledger=heat["reset"](math.asin(math.sqrt(float(x))),r,float(p))
            single=heat["reduced"](physical,[1],(2,2,2))
            q=p+x*(r-p)
            close(single,np.diag([1-float(q),float(q)]))
            state,bath=effective(full,float(q),ref)
            drift=(7*q-2)/10
            close(np.trace(state[2:,2:]),.5+float(drift))
            close(bath[1,1],float(q-drift))
            close(ledger["heat_into_bath_gap_units"],float(q-p))
            branch.append({"record":r,"thermal_port_excited":str(q),"up_given_four":str(q),
                           "down_given_six":str(Fraction(2,5)*(1-q)),
                           "six_population_change":str(drift),"next_bath_excited":str(q-drift),
                           "first_heat_in_gap_units":str(q-p)})
        cases.append({"preparation":str(p),"feedback_x":str(x),"branches":branch})
    # Reuse the native two-port analyser from 1821. A direct contact on B cannot
    # separate the two histories; following the analyser it can.
    tested_differences=[]
    for r in (0,1):
        source=np.kron(np.diag([1-r,r]),np.diag([1-float(src),float(src)]))
        raw=[flow["evolve"](flow["pulse"](t),source) for t in (math.pi/4,3*math.pi/4)]
        qraw=[flow["tr"](v,flow["N_B"]) for v in raw]
        close(qraw[0],qraw[1])
        after=[flow["tr"](flow["evolve"](flow["pulse"](math.pi/4),v),flow["N_B"]) for v in raw]
        close(after,[r,float(src)])
        diff=np.trace((effective(full,after[0],ref)[0]-effective(full,after[1],ref)[0])[2:,2:]).real
        close(diff,float(Fraction(7,10)*(r-src)))
        tested_differences.append(str(Fraction(7,10)*(r-src)))
    return dict(source_hashes={k:hashlib.sha256((HERE/INPUTS[k]).read_bytes()).hexdigest()
                               for k in ("previous_boundary_code","previous_thermal_code","previous_flow_code")},
                hard_contact_gamma=1, star_labels=[list(pair) for pair in pairs if 0 in pair],
                pair_count=len(pairs),centered_projector_gram_rank=9,
                least_independent_positive_pair_labels=5,reference_bath_population=str(pstar),
                beta_star_times_gap=round(math.log(2.5),13),
                target_gibbs_conditional_cases=cases,
                hidden_record_information_nats=round(.45*math.log(.9)+.55*math.log(1.1),13),
                attended_flow_probability_splits_record_zero_then_one=tested_differences)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=run()
    out=HERE/"results.json"
    if args.check:
        if data!=json.loads(out.read_text(encoding="utf-8")):
            raise SystemExit("Saved results do not match.")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("1823",hashlib.sha256(out.read_bytes()).hexdigest()[:12])
