"""Joint sector receipts and the delayed phase test on the physically returned slot."""

import argparse
import hashlib
import json
import math
import runpy
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def close(a,b):
    np.testing.assert_allclose(a,b,atol=2e-11,rtol=0)


def physical_source():
    old = runpy.run_path(str(HERE.parent/"../archive_1818_1854/1823/check.py"))
    initial = runpy.run_path(str(HERE.parent/"../archive_1818_1854/1823"/old["INPUTS"]["previous_boundary_code"]))
    vs = old["embed_pairs"](initial)
    us = [old["contact"](vs[j,5], math.pi/2).reshape(7,2,7,2) for j in (0,1,4)]
    ref = np.diag([.25]*2+[.1]*5)
    def element(x,y):
        state = ref
        for u,a,b in zip(us,x,y):
            state = sum(u[:,i,:,a]@state@u[:,i,:,b].conj().T for i in (0,1))
        return state
    diff = element((0,1,0),(0,0,1))-element((1,1,0),(1,0,1))
    signed = 1j*(diff-diff.conj().T)*20/343
    p0 = vs[0,5] @ vs[0,5].conj().T
    p2 = vs[2,5] @ vs[2,5].conj().T
    close(p2@p0@p2, p2/4)
    phase0 = np.eye(7,dtype=complex)
    phase0[2:,2:] += (1j-1)*p0
    states = [phase0@(ref + sign*signed)@phase0.conj().T for sign in (1,-1)]
    return old,vs,states,p0


def two_station_gate(old, vs):
    # Index order: first shell, travelling two-level slot, second shell.
    emitter = np.kron(old["contact"](vs[2,5],math.pi/2).conj().T, np.eye(7))
    receiver_u = old["contact"](vs[4,5],math.pi/2)
    receiver = np.kron(np.eye(7),receiver_u.reshape(7,2,7,2).transpose(1,0,3,2).reshape(14,14))
    cold = np.array([[1.],[0.]])
    second_ready = np.eye(7)[:,:2]
    initial = np.kron(np.eye(7), np.kron(cold, second_ready))
    transfer = receiver @ emitter
    paid = transfer @ initial
    close(paid.conj().T @ paid,np.eye(14))
    return emitter,receiver,initial,paid


def calculate():
    old,vs,states,p0 = physical_source()
    emitter, receiver, initial, paid = two_station_gate(old,vs)
    four = np.diag([1,1,0,0,0,0,0])
    six = np.eye(7)-four
    a6 = np.kron(six,np.eye(14))
    b6 = np.kron(np.eye(14),six)
    close((a6@b6)@paid,0)
    close((a6+b6)@paid,paid@np.kron(six,np.eye(2)))
    close(np.kron(np.eye(7),np.kron(np.diag([0,1]),np.eye(7)))@paid,0)
    test = np.zeros((7,7),dtype=complex)
    test[2:,2:] = p0
    result = {}
    for label,rho,delta in zip(("plus","minus"),states,(-F(5,196),F(5,196))):
        initial_rho = np.kron(rho,np.eye(2)/2)
        final = paid @ initial_rho @ paid.conj().T
        r = F(1,5)+delta
        close(np.trace(b6@final),float(r))
        close(np.trace(a6@final),float(F(1,2)-r))
        ideal, classical = [],[]
        for angle in (0, math.pi/2, math.pi, 3*math.pi/2):
            local_phase = np.kron(np.eye(7),np.kron(np.diag([1,np.exp(1j*angle)]),np.eye(7)))
            return_gate = initial.conj().T @ emitter.conj().T @ local_phase @ receiver.conj().T
            close((return_gate@paid).conj().T @ (return_gate@paid),np.eye(14))
            rest = np.eye(98)-b6
            marked = b6 @ final @ rest
            diagonal = rest @ final @ rest + b6 @ final @ b6
            for coherence, panel in ((1,ideal),(0,classical)):
                preserved = diagonal + coherence*(marked + marked.conj().T)
                returned = return_gate@preserved@return_gate.conj().T
                close(np.trace(returned),1)
                probability = np.trace(np.kron(test,np.eye(2))@returned).real
                predicted = F(1,5)-delta*(1-coherence*round(math.cos(angle)))/2
                close(probability,float(predicted))
                panel.append(str(predicted))
            overlap = .3 + .4j
            preserved = diagonal + overlap*marked + (overlap*marked).conj().T
            rho_return = return_gate @ preserved @ return_gate.conj().T
            predicted = .2-float(delta)*(1-(overlap*np.exp(1j*angle)).real)/2
            close(np.trace(np.kron(test,np.eye(2))@rho_return),predicted)
        result[label] = {"receiver_up":str(r), "emitter_still_up":str(F(1,2)-r),
                         "independent_substitute_double_up":str(r*(F(1,2)-r)),
                         "true_return_cold_0_pi2_pi_3pi2":ideal,
                         "dephased_return_cold_0_pi2_pi_3pi2":classical}
    result["signed_difference_of_two_challenges"] = "5/98"
    result["per_cell_error_for_disjoint_cross_contrast_at_ideal_vs_zero"] = "5/784"
    result["contrast_bound_at_balanced_area_read_error_1pct"] = round(float(F(5,98))*2*math.sqrt(.01*.99),12)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate()
    path = HERE/"independent_results.json"
    if args.check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("two-station test failed")
    else:
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
