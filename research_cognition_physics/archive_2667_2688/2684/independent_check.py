"""Endpoint controls from flag statistics, relative echoes, and restricted Clifford gates."""
import argparse
from collections import deque
import hashlib
from itertools import product
import json
import math
from pathlib import Path

import numpy as np


I = np.eye(2)
X = I[::-1].copy()
Z = np.diag([1.,-1.])
Y = 1j*X@Z


def close(a,b):
    assert np.linalg.norm(a-b) < 1e-10


def rounded(x):
    return 0. if abs(x) < 1e-10 else round(float(x), 9)


def rot(p,t):
    return math.cos(t)*np.eye(len(p))-1j*math.sin(t)*p


def setup(s):
    flag = np.kron(Z,I)
    axis = np.kron(Y,X)
    # The fine dynamics jump by two in operator norm, while the recorded
    # coarse flag and its coherent echo vary continuously.
    gauge = np.diag([1.,-1.,1.,-1.]) if s >= 0 else np.eye(4)
    path = gauge @ rot(axis, s)
    g = path.conj().T @ flag @ path
    return path, g


def tomography():
    states = [(I+Z)/2,(I-Z)/2,(I+X)/2,(I+Y)/2]
    duals = [(I+Z-X-Y)/2,(I-Z-X-Y)/2,X,Y]
    probes = [np.kron(a,b) for a,b in product(states,repeat=2)]
    dual = [np.kron(a,b) for a,b in product(duals,repeat=2)]
    close(np.array([[np.trace(r@f) for f in dual] for r in probes]), np.eye(16))
    t0, g0 = setup(-.00001)
    t1, g1 = setup(.00001)
    prob = []
    for g in (g0, g1):
        effect=(np.eye(4)+g)/2
        p = np.array([np.trace(effect@r).real for r in probes])
        close(sum(v*f for v,f in zip(p,dual)),effect)
        prob.append(p)
    maxdiff=np.max(abs(prob[0]-prob[1]))
    jump=np.linalg.norm(g0-g1,2)
    u=g0.conj().T@g1
    direction=np.eye(4).ravel()/2
    out=np.kron(u,np.eye(4))@direction
    rho=np.vdot(direction,out)
    leak=np.linalg.norm(out-rho*direction)
    close(1-leak**2, abs(np.trace(u)/4)**2)
    residual=np.linalg.norm(u-np.exp(1j*np.angle(np.trace(u)))*np.eye(4),2)
    assert residual <= math.sqrt(8)*leak+1e-12
    return {"implementation_jump":rounded(np.linalg.norm(t0-t1,2)),
            "echo_distance":rounded(jump), "max_probe_probability_difference":rounded(maxdiff),
            "effect_upper_from_probe_readings":rounded((3+math.sqrt(3))**2*maxdiff),
            "relative_bell_perpendicular_norm":rounded(leak)}


def clifford():
    pauli=[I,X,Y,Z]
    words=[np.kron(a,b) for a,b in product(pauli,repeat=2)]
    h=(X+Z)/math.sqrt(2)
    cx=np.eye(4)[[0,1,3,2]]
    gate=[np.kron(h,I),np.kron(I,h),cx]
    def orbit(gates):
        seen={8}
        queued=deque(seen)
        while queued:
            old=queued.popleft()
            for s in gates:
                p=s@words[old]@s.conj().T
                weight=abs(np.array([np.trace(q@p)/4 for q in words]))
                idx=int(np.argmax(weight))
                close(weight[idx],1.)
                if idx not in seen:
                    seen.add(idx)
                    queued.append(idx)
        return len(seen)
    real=orbit(gate)
    phase=np.diag([1,1j])
    full=orbit(gate+[np.kron(phase,I),np.kron(I,phase)])
    assert real==6 and full==15
    # Squared overlap of an arbitrary real pure data state with |+i>.
    target=np.array([1,1j])/math.sqrt(2)
    best=np.linalg.eigvalsh(np.outer(target,target.conj()).real)[-1]
    # Flag probability changes under an internal rotation for a fourth-power
    # fine readout even though the coarse echo is exactly unchanged.
    vector=np.array([1.,0.,1.,0.])/math.sqrt(2)
    mixer=np.eye(4)
    mixer[:2,:2]=rot(Y,math.pi/4).real
    flag=np.kron(Z,I)
    close(mixer.T@flag@mixer,flag)
    raw=[]
    for v in (vector,mixer@vector):
        power=abs(v)**4
        raw.append(rounded(power[:2].sum()/power.sum()))
    return {"real_clifford_orbit":real,"complex_clifford_orbit":full,
            "real_data_best_phase_target_overlap":rounded(best),
            "fixed_echo_fourth_power_flag_probabilities":raw}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=dict(endpoints=tomography(),missing_operational_conditions=clifford())
    data=(json.dumps(payload,indent=2,allow_nan=False)+"\n").encode("utf-8")
    path=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert data==path.read_bytes()
    else:
        path.write_bytes(data)
        print(data.decode())
    print("2684 independent PASS",hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__":
    main()
