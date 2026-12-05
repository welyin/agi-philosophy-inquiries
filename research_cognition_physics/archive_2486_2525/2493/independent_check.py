"""Separate recoiling emitters in two equal periodic guides; energies c=hbar=p=1."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
P=1.
M=20.
MASS=1.
FIELD_E=math.hypot(MASS,P)
ER=P**2/(2*M)


def joint_output(source):
    # Conditions are total occupation K=1. Direction state is the balanced coherent pair.
    # Each rail initially carries one paid packet with energy FIELD_E.
    directions=(1,-1)
    source_q=(1,-1)
    final_q=(-2,0,2)
    trans=np.zeros((2,3,2,2),complex)
    for i,s in enumerate(directions):
        for j,q in enumerate(source_q):
            f=q-s
            # Per-station kinetic energy and the change of a sharp, finite auxiliary work cell.
            kinetic_before=q*q*ER
            kinetic_after=f*f*ER
            bank_start=4*ER
            bank_end=bank_start+kinetic_before-kinetic_after
            assert bank_end>=0
            np.testing.assert_allclose([f+s,-f-s],[q,-q])
            np.testing.assert_allclose(kinetic_before+bank_start+FIELD_E,
                                       kinetic_after+bank_end+FIELD_E)
            trans[i,final_q.index(f),i,j]=1
    iso=trans.reshape(6,4)
    np.testing.assert_allclose(iso.conj().T@iso,np.eye(4))
    state=iso@np.kron(np.ones((2,2))/2,source)@iso.conj().T
    return state.reshape(2,3,2,3)


def statistics(source):
    state=joint_output(source)
    unconditional=np.trace(state,axis1=1,axis2=3)
    zero=state[:,1,:,1]
    prob=zero.trace().real
    remaining=(unconditional-zero)/(1-prob)
    shell=zero/prob
    energy_marks=np.trace(state,axis1=0,axis2=2)
    np.testing.assert_allclose(energy_marks.diagonal(),[.25,.5,.25])
    np.testing.assert_allclose(remaining,np.eye(2)/2)
    assert abs(np.linalg.eigvalsh(unconditional)[0])<1 and abs(prob-.5)<1e-14
    rounded=lambda z:[round(float(z.real),10)+0.,round(float(z.imag),10)+0.]
    return {"recoil_minus2_zero_plus2":np.real(energy_marks.diagonal()).tolist(),
            "coherence_multiplier_all_opposite_pairs":rounded(2*unconditional[0,1]),
            "coherence_multiplier_given_zero_recoil":rounded(2*shell[0,1]),
            "coherence_multiplier_given_nonzero_energy":rounded(2*remaining[0,1]),
            "source_local_charge_marginal":[.5,.5]}


def calculate():
    rows={}
    for phase in (0.,math.pi/2,math.pi):
        vector=np.array([1.,np.exp(1j*phase)])/math.sqrt(2)
        rows[str(round(phase,8))]=statistics(np.outer(vector,vector.conj()))
    rows["incoherent"]=statistics(np.eye(2)/2)
    rate={}
    for name,w in (("quarter",.25),("third",1/3)):
        rate[name]={"opposite_directions_per_all_starts":round(2*w*(1-w),10),
                    "zero_recoil_and_opposite_per_all_starts":round(w*(1-w),10)}
    return {"round":2493,"p":P,"matter_mass":MASS,"field_energy":round(FIELD_E,10),
            "support_mass":M,"one_support_initial_kinetic":ER,
            "one_support_work_given_zero_and_nonzero_final_momentum":[-ER,3*ER],
            "conditional_rows":rows,"all_starts_two_pairs":rate}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=json.dumps(calculate(),indent=2)+"\n"
    target=HERE/"independent_results.json"
    if args.check:
        assert target.read_text(encoding="utf-8")==out
    else:
        target.write_text(out,encoding="utf-8")
    print("2493 independent",hashlib.sha256(out.encode()).hexdigest()[:12])
