"""Two archived sources as each other's reference for a local stress correlation."""

import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
STAGE=HERE.parent


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=4e-12)


def emit():
    prior=runpy.run_path(str(STAGE/"1836"/"check.py"))
    gamma,_,field,gen,*_=prior["prep"]()
    w,v=gen[2:7,7:9],gen[2:7,14:16]
    u,s,_=np.linalg.svd(w.conj().T@v)
    close(s,[1,0])
    four=np.pad(u[:,0],(0,5))
    six=np.pad(w@u[:,0],(2,0))
    close(w@u[:,0],v@u[:,0])
    ucontact=field["unitary"](gen,math.asin(1/math.sqrt(5))/math.sqrt(2))
    converter=runpy.run_path(str(STAGE/"1838"/"check.py"))["converter"]()
    state=(np.kron(converter,np.eye(7))@ucontact@np.kron([1,0,0],six)).reshape(3,7)
    psi=np.array([[np.vdot(four,state[f]) for f in range(2)],
                  [np.vdot(six,state[f]) for f in range(2)]])
    close(abs(psi)**2,[[0,.2],[.8,0]])
    certified=gamma[0,0].real*np.vdot(six,six).real/10
    close(certified,1/18)
    return psi,certified


def stress(component, phase):
    # N=2 suffices for the vacuum--one-pair matrix elements of the
    # normal-ordered polynomial. No field cutoff is assumed in the proof.
    a=np.diag(np.sqrt([1,2]),1)
    left,right=np.kron(a,np.eye(3)),np.kron(np.eye(3),a)
    omega=math.sqrt(2)
    annihilator=-1j*((omega-component)*left+(omega+component)*right)/math.sqrt(2*omega)
    deriv=annihilator+annihilator.T.conj()
    square=deriv@deriv
    boxed=((square-square[0,0]*np.eye(9))/(2*omega))[np.ix_([0,4],[0,4])]
    evolution=np.diag([1,np.exp(1j*phase)])
    return evolution@boxed@evolution.conj().T


def conditioned(psi,angle,negative):
    # Orders: boundary1, boundary2, KG1, KG2.
    full=np.einsum("if,jg->ijfg",psi,psi).reshape((4,4))
    c,s=math.cos(angle),math.sin(angle)
    weights=[0,s if not negative else c,c if not negative else -s,0]
    flagged=np.array(weights)@full
    weight=np.vdot(flagged,flagged).real
    close(weight,4/25)
    return flagged/math.sqrt(weight)


def run():
    psi,certified=emit()
    stress0=stress(0,0)
    close(stress0,[[0,-.5],[-.5,1]])
    total=np.diag([0,1,1,2])
    rel=np.array([[0,-.5],[-.5,1]])
    projected=np.kron(stress0,stress0)[np.ix_([1,2],[1,2])]
    close(projected,[[0,.25],[.25,0]])
    # Twirling by a shared time gives all and only the equal-total-energy
    # blocks (three discrete times suffice for this particular support).
    twirl=sum(np.kron(stress(0,t),stress(0,t))
              for t in (0,2*np.pi/3,4*np.pi/3))/3
    close(twirl@total,total@twirl)
    close(twirl,[[0,0,0,0],[0,0,.25,0],[0,.25,0,0],[0,0,0,1]])
    rows={}
    for name,theta in (("balanced",np.pi/4),("minimum_relational_stress",np.pi/8)):
        for negative in (False,True):
            label=name+("_minus" if negative else "_plus")
            state=conditioned(psi,theta,negative)
            local=np.vdot(state,np.kron(stress0,np.eye(2))@state).real
            corr=np.vdot(state,twirl@state).real
            close(corr,(-1 if negative else 1)*np.sin(2*theta)/4)
            assert local>=0
            for t in (.31,1.47,2.11):
                test=np.kron(stress(0,2+t),stress(0,2))
                close(np.vdot(state,test@state),corr*math.cos(t))
            rows[label]={"local_first_box":round(local,10),
                         "two_box_stress_product":round(corr,10),
                         "uniform_half_pi_relative_phase_product":round(2*corr/np.pi,10)}
            if not negative:
                line=state[[1,2]]
                rr=np.vdot(line,rel@line).real
                rows[label]["first_box_clock_completed_stress"]=round(rr,10)
                if name=="minimum_relational_stress":
                    close(rr,(1-np.sqrt(2))/2)
            else:
                # Registered feedback may exchange the target box and reverse
                # the sign of its occupied level using an energy-preserving gate.
                corrected=state[[0,2,1,3]]*np.array([1,1,-1,-1])
                correct=conditioned(psi,theta,False)
                close(abs(np.vdot(correct,corrected)),1)
    # Partial transposition witnesses the coherences on the one-pair sector.
    ppt_min_factor=(2-math.sqrt(5))/4
    return {"each_material_prep_probability":"1/18",
            "each_interference_flag_given_two_preps":"4/25",
            "all_trials_either_flag_with_relabel_and_phase":"2/2025",
            "transverse_stress_rows":rows,
            "least_separable_product_if_population_leakage_le_0p01":
                round(.01*ppt_min_factor,10),
            "unconditional_source_pair_field_product":round(abs(psi[0,1])**4,10)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=HERE/"independent_results.json"
    data=run()
    if args.check:
        if data!=json.loads(out.read_bytes()):
            raise SystemExit("Two-source stress certificate differs.")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("1841 independent",hashlib.sha256(out.read_bytes()).hexdigest()[:12])
