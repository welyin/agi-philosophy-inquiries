"""Audit a single photon bus with two physically flown phase-echo visits to station B."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))
I=np.eye(2,dtype=complex)
X=np.array([[0,1],[1,0]],complex)
Z=np.diag([1.,-1.]).astype(complex)
H=np.array([[1,1],[1,-1]],complex)/np.sqrt(2)
S=np.diag([1,1j])
eq=np.diag([1j,1.,1.,1j])
cz=np.diag([1,1,1,-1]).astype(complex)
W=np.kron(X,Z)+np.kron(Z,X)


def visits(a,b,F,R,drifts=(0.,0.),mark_after_first=False):
    """Time order, including the inverting pulse at A and each real free return."""
    log=[]
    u=I.copy()
    xa=X if a else I
    zb=Z if b else I
    def gate(op):
        nonlocal u
        u=op@u
    for delta in drifts:
        gate(xa)
        if mark_after_first and not log:
            log.append(u.copy())
        gate(F)
        gate(zb)
        gate(R)
        gate(X)
        gate(F)
        gate(R)
        gate(np.diag(np.exp(.5j*delta*np.array([-1.,1.]))))
        gate(X)
    return u


def network(F,R,drifts=(0.,0.)):
    full=np.zeros((8,8),complex)
    for a in range(2):
        for b in range(2):
            i=2*a+b
            full[2*i:2*i+2,2*i:2*i+2]=visits(a,b,F,R,drifts)
    return full


def endpoint_state(full,initial_bus):
    src=np.kron(np.ones(4)/2,initial_bus)
    final=(full@src).reshape(4,2)
    return final@final.conj().T


def run():
    assert np.linalg.norm(np.kron(S,S)@eq-1j*cz)<1e-12
    rng=np.random.default_rng(P["seed"])
    target=np.kron(cz,I)
    max_error=0.
    robust_error=0.
    min_w=3.
    drift=P["drift_bounds_rad"]
    coeff=sum(2*np.sin(abs(x)/4) for x in drift)
    for _ in range(18):
        F=np.diag(np.exp(1j*rng.uniform(-np.pi,np.pi,2)))
        R=np.diag(np.exp(1j*rng.uniform(-np.pi,np.pi,2)))
        phase=np.linalg.det(R@F)**2
        full=network(F,R)
        max_error=max(max_error,np.linalg.norm(full-phase*target,ord=2))
        assert max_error<1e-12
        distorted=network(F,R,drift)
        err=np.linalg.norm(distorted-phase*target,ord=2)
        # The extra drifts were chosen trace-free, so no unknown overall phase needs fitting.
        assert err<=coeff+1e-12
        robust_error=max(err,robust_error)
        ket=rng.normal(size=2)+1j*rng.normal(size=2)
        ket/=np.linalg.norm(ket)
        min_w=min(min_w,np.trace(W@endpoint_state(distorted,ket)).real)
    mixed=network(H,H)
    assert np.linalg.norm(mixed-np.eye(8))<1e-12
    w_mixed=np.trace(W@endpoint_state(mixed,np.array([1,0]))).real
    # Dephasing the first conveyed bit after controlled-X leaves classically correlated outputs.
    graph=cz@np.ones(4)/2
    rho=np.outer(graph,graph.conj())
    rho[:2,2:]=rho[2:,:2]=0
    w_which=np.trace(W@rho).real
    assert abs(w_mixed)<1e-12 and abs(w_which-1)<1e-12
    op_budget=coeff+P["local_total_gate_operator_error"]
    weight_before_measurement=2-4*op_budget
    weighted_bound=weight_before_measurement-2*P["outcome_calibration_per_correlator"]
    survival=P["one_leg_survival"]**P["one_way_legs"]
    q=float(Fraction(P["ready_per_qualified"]))
    assert survival*weighted_bound>1 and weighted_bound>1
    return {"round":2651,"max_full_gate_error":max_error,"drift_operator_bound":coeff,
            "largest_simulated_drifts_error":robust_error,"lowest_simulated_graph_witness":min_w,
            "which_rail_retained_environment_witness":w_which,
            "same_round_trip_identity_but_one_way_H_witness":w_mixed,
            "pre_measurement_witness_lower_bound":weight_before_measurement,
            "witness_lower_after_calibration":weighted_bound,"eight_leg_survival":survival,
            "return_per_qualified_heat_trial":q*survival,
            "lower_raw_witness_per_loaded_photon":survival*weighted_bound,
            "lower_raw_witness_per_qualified_heat_trial":q*survival*weighted_bound,
            "local_classical_raw_bound_per_qualified_heat_trial_given_return_flag":q*survival,
            "pure_flight_time_lower_ns":P["one_way_legs"]*P["distance_m"]/P["group_velocity_m_per_s"]*1e9}


def tidy(obj):
    if isinstance(obj,dict): return {k:tidy(v) for k,v in obj.items()}
    if isinstance(obj,list): return [tidy(v) for v in obj]
    if isinstance(obj,(float,np.floating)): return round(float(obj),10)
    return obj


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=tidy(run())
    path=HERE/"results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8-sig"))==result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])


if __name__=="__main__":
    main()