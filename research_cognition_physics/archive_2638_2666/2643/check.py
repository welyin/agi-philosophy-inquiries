"""Read the actual two-rail inventory with one or two independently supplied species."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))
F=Fraction


def ledger():
    output={}
    for name,value in P["thermal_positive"].items():
        q=F(value)
        n=P["positive_slots"]
        slots=[(0,1-q),(1,q)]
        known=[1,1,1,-1]
        routes=[(0,1-q),(1,q*F(3,4)),(-1,q*F(1,4))]
        def real_factor(total):
            return [1,0,-1,0][total%4]
        def imag_factor(total):
            return [0,1,0,-1][total%4]
        fixed=[F(0),F(0)]
        iid=[F(0),F(0)]
        for states in itertools.product(slots,repeat=n):
            weight=math.prod(v[1] for v in states)
            total=sum(v[0]*sign for v,sign in zip(states,known))
            fixed[0]+=weight*real_factor(total)
            fixed[1]+=weight*imag_factor(total)
        for states in itertools.product(routes,repeat=n):
            weight=math.prod(v[1] for v in states)
            total=sum(v[0] for v in states)
            iid[0]+=weight*real_factor(total)
            iid[1]+=weight*imag_factor(total)
        output[name]={"q":str(q),"r":P["negative"][name],"net_quanta":str(q-F(P["negative"][name])),
                      "expected_qualified_trials_for_four":str(n/q),"four_slot_herald_success":str(q**n),
                      "unconditioned_four_slots_fixed_arm_C":[str(x) for x in fixed],
                      "unconditioned_four_slots_iid_arm_C":[str(x) for x in iid]}
    return output


def physical_phases():
    n=P["positive_slots"]
    p=F(P["rail_A_probability"])
    chi=np.pi*float(F(P["contact_angle_pi"]))
    # A bit denotes a slot in rail A. The old partner is an arbitrary register.
    configurations=list(itertools.product([0,1],repeat=n))
    nA=np.array([sum(conf) for conf in configurations])
    nB=n-nA
    weights=np.array([float(p**k*(1-p)**(n-k)) for k in nA])
    assert np.isclose(weights@nA,P["fixed_A"])
    K=np.dot(weights,np.exp(1j*chi*(nA-nB)))
    Kfixed=np.exp(1j*chi*(2*P["fixed_A"]-n))
    # Distinct old, orthogonal records form an adversarial purification.
    omega=np.diag(np.sqrt(weights)).astype(complex)
    shared=np.zeros((2,2,len(weights),len(weights)),complex)
    for i,counts_i in enumerate((nA,nB)):
        for j,counts_j in enumerate((nA,nB)):
            phase=np.exp(1j*chi*(counts_i+counts_j))
            shared[i,j]=phase[:,None]*omega/2
    flattened=shared.reshape(4,-1)
    reduced=flattened@flattened.conj().T
    x=np.array([[0,1],[1,0]],complex)
    y=np.array([[0,-1j],[1j,0]],complex)
    observed=np.trace(reduced@(np.kron(x,x)+np.kron(y,y))).real
    assert abs(observed-1)<1e-12
    for i,j in ((0,1),(1,0)):
        assert np.linalg.norm(2*shared[i,j]-np.exp(1j*chi*n)*omega)<1e-12
    rho_one=np.trace(reduced.reshape(2,2,2,2),axis1=1,axis2=3)
    independent=np.kron(rho_one,rho_one)
    copies=np.trace(independent@(np.kron(x,x)+np.kron(y,y))).real
    assert np.isclose(copies,abs(K)**2)
    assert np.isclose(K,1/16) and np.isclose(Kfixed,-1)
    # Half diamond distance, saturated on a probe entangled with a spectator.
    bell=np.array([1,0,0,1],complex)/np.sqrt(2)
    rho=np.outer(bell,bell.conj())
    error=rho.copy()
    error[:2,:2]=0
    error[2:,2:]=0
    error[:2,2:]*=K-Kfixed
    error[2:,:2]*=(K-Kfixed).conjugate()
    trace_distance=np.abs(np.linalg.eigvalsh(error)).sum()/2
    assert abs(trace_distance-17/32)<1e-12
    # Joint state of one independent probe and the whole pump/old partner.
    centered=np.dot(weights,np.exp(.5j*chi*((nA-nB)-(2*float(p)-1)*n)))
    worst_joint_distance=np.sqrt(1-centered.real**2)
    assert np.isclose(centered.real,3/8)
    return {"full_slots":{"same_mean_counts":[3,1],"single_fixed_contrast":-1,
                          "single_iid_contrast":"1/16","symmetric_detector_probability":["0","17/32"],
                          "shared_photon_and_mass_exchange_observable":round(float(observed),12),
                          "independent_pumps_exchange_observable":round(float(copies),12),
                          "probe_plus_unseen_partner_max_trace_distance_to_fixed_plate":"17/32",
                          "full_pump_and_old_partner_pure_error_worst":round(float(worst_joint_distance),10)}}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result={"round":2643,"heat_ledgers":ledger(),**physical_phases()}
    target=HERE/"results.json"
    if args.check:
        assert result==json.loads(target.read_text(encoding="utf-8-sig"))
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])


if __name__=="__main__":
    main()