"""Deadline-resolved equal-charge delivery and heralded exact correction."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def check_close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2e-13)


def pulse(rail, receiver, theta):
    # Vacuum, sender rails, first storage rails, second storage rails.
    source, target = 1+rail, 1+2*receiver+rail
    u = np.eye(7,dtype=complex)
    c, s = np.cos(theta), -1j*np.sin(theta)
    u[np.ix_([source,target],[source,target])] = [[c,s],[s,c]]
    return u


def model():
    probs = np.array([[9,1],[1,9]],dtype=float)/16
    charge = np.diag([0,1,1,1,1,1,1])
    u = np.eye(7,dtype=complex)
    remaining = np.ones(2)
    for j, pair in enumerate(probs, start=1):
        for a in range(2):
            gate = pulse(a,j,np.arcsin(np.sqrt(pair[a]/remaining[a])))
            check_close(gate@charge,charge@gate)
            u = gate@u
        remaining -= pair
    marker = np.eye(7)
    marker[6,6] = -1
    u = marker@u
    check_close(u.conj().T@u,np.eye(7))
    branches = [u[3:5,1:3],u[5:7,1:3]]
    for j,k in enumerate(branches):
        check_close(k,np.diag(np.diag(k)))
        check_close(abs(np.diag(k))**2,probs[j])
    check_close(remaining,[3/8,3/8])
    return branches, probs


def bell_density():
    bell = np.array([1,0,0,1],dtype=complex)/np.sqrt(2)
    return np.outer(bell,bell.conj())


def honest_arrival_output(rho, maps, p):
    # Target receiver has two live rails and an orthogonal erasure level.
    out = np.zeros((6,6),dtype=complex)
    for k in maps:
        extended = np.kron(k,np.eye(2))
        out[:4,:4] += extended@rho@extended.conj().T
    out[4:,4:] = (1-p)*np.trace(rho.reshape(2,2,2,2),axis1=0,axis2=2)
    return out


def run():
    branches, probs = model()
    p = float(sum(probs[:,0]))
    plus = np.ones((2,2))/2
    pauli_x = np.array([[0,1],[1,0]],dtype=complex)
    pauli_y = np.array([[0,-1j],[1j,0]])
    clock_coherence = []
    corrected = []
    exact_branches = []
    for k,pair in zip(branches,probs):
        rho = k@plus@k.conj().T
        c = np.trace(pauli_x@rho)-1j*np.trace(pauli_y@rho)
        check_close(c,k[0,0]*k[1,1].conj())
        clock_coherence.append(c)
        corrected_k = np.diag([np.exp(-1j*np.angle(c)),1])@k
        corrected.append(corrected_k)
        accept = np.diag(np.sqrt(min(pair)/pair))
        exact = accept@corrected_k
        check_close(exact,exact[0,0]*np.eye(2))
        exact_branches.append(exact)
    complete = sum(abs(c) for c in clock_coherence)
    pooled = abs(sum(clock_coherence))
    for trace, maps in ((complete, corrected),(pooled,branches)):
        rho = bell_density()
        result = honest_arrival_output(rho,maps,p)
        target = np.zeros((6,6),dtype=complex)
        target[:4,:4] = rho
        half_distance = sum(abs(np.linalg.eigvalsh(result-target)))/2
        check_close(half_distance,1-(p+trace)/2)
        check_close(np.trace(target@result),(p+trace)/2)
    exact_prob = sum(abs(k[0,0])**2 for k in exact_branches)
    check_close(exact_prob,1/8)
    # If recording of time can be delayed, a rail-controlled orthogonal
    # rotation resets each complete success waveform without observing the rail.
    for a in (0,1):
        waveform = 1j*np.array([k[a,a] for k in branches])/np.sqrt(p)
        v, w = waveform.real
        check_close(waveform,[v,w])
        sorter = np.array([[v,w],[-w,v]])
        check_close(sorter@waveform,[1,0])
    sq_hellinger = 1-sum(np.sqrt(probs[:,0]*probs[:,1]))/p
    return {
        "prob_by_time_and_rail":probs.tolist(),
        "deadline_success_each_rail":p,
        "registered_coherences":[round(z.real,12) for z in clock_coherence],
        "normalized_histogram_Hellinger_squared":round(sq_hellinger,12),
        "min_half_diamond_using_time_flags":round(1-(p+complete)/2,12),
        "min_half_diamond_for_pooled_port":round(1-(p+pooled)/2,12),
        "min_half_diamond_before_which_time_copy_with_coherent_sorter":round(1-p,12),
        "max_honest_exact_probability_retaining_time_marks":round(exact_prob,12),
        "max_honest_exact_probability_with_unrecorded_coherent_sorter":p,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    out = HERE/"independent_results.json"
    data = run()
    if args.check:
        if json.loads(out.read_bytes()) != data:
            raise SystemExit("Deadline delivery receipt differs.")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("1832 independent",hashlib.sha256(out.read_bytes()).hexdigest()[:12])
